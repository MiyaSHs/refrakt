# SPDX-License-Identifier: MIT-0
"""Interior noise (candidates can look "noisier inside characters than v6" on the art-check photos).

  photo_noise(models)   high-frequency energy of each model's depth inside the character on the art-check photos
                        ($REFRAKT_TEST_IMAGES). Character = the near component of DA3-Mono-L's depth (Otsu split of
                        its normalised inverse depth, largest near component), eroded by 3 % of the short side, minus
                        a 6 px band around DA3's own depth edges. Value = mean |d - gaussian(d)| of the model's
                        normalised (1..99.9 %) inverse depth there, in % of the depth range (lower = cleaner).
  gt_audit(...)         the same measure on the GT itself, per dataset (evaluate.interior_noise's inoise_gt), plus
                        quantisation (distinct GT values per near-interior pixel), over train frames.
  gt_sheet(...)         zoomed, contrast-stretched GT crops of the noisiest near interiors.
usage: python -m refrakt_ml.interior photos MODEL[,MODEL...] [--json out]
       python -m refrakt_ml.interior audit [--frames 200] [--json out] [--sheet out.jpg]
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from PIL import Image

from .evaluate import dilate, hf
from .try_images import ART, ART_CACHE, EXT, make, norm01, to_image_res, wait_vram, NEED

DATA = os.path.expanduser("~/.cache/refrakt/datasets")


def _imgs():
    out = {}
    for f in sorted(f for f in glob.glob(os.path.join(ART, "*")) if f.lower().endswith(EXT)):
        im = Image.open(f).convert("RGB")
        if max(im.size) > 1280:  # same working size as try_images.art_check
            sc = 1280 / max(im.size)
            im = im.resize((round(im.width * sc), round(im.height * sc)), Image.LANCZOS)
        out[f] = im
    return out


def _pred(name, imgs):
    """{file: inverse depth at image resolution}; DA3 / v6 from the art-check cache when present."""
    out, todo = {}, []
    for f in imgs:
        cp = os.path.join(ART_CACHE, name, f"{os.path.basename(f)}.{int(os.path.getmtime(f))}.npy")
        if os.path.exists(cp):
            out[f] = torch.from_numpy(np.load(cp))
        else:
            todo.append(f)
    if todo:
        wait_vram(NEED.get(name, 4.0 if os.path.exists(name) else 1.5))
        (fn, m), _ = make(name, "da3mono-l")
        for f in todo:
            out[f] = fn(imgs[f]).float().cpu()
        del fn, m
        torch.cuda.empty_cache()
    return {f: to_image_res(p, imgs[f]).float() for f, p in out.items()}


def _otsu(x):
    h, e = np.histogram(x, 256, (0, 1))
    p = h / max(1, h.sum())
    w = np.cumsum(p)
    mu = np.cumsum(p * (e[:-1] + e[1:]) / 2)
    var = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    return float(e[int(np.nanargmax(var)) + 1])


def char_masks(imgs, ref="da3mono-l"):
    import cv2
    pred = _pred(ref, imgs)
    out = {}
    for f, im in imgs.items():
        d = norm01(pred[f]).numpy()
        fg = (d > _otsu(d)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(fg, 8)
        if n > 1:
            fg = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        r = max(2, int(0.03 * min(im.size)))
        fg = cv2.erode(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        edges = torch.from_numpy(hf(torch.from_numpy(d)).numpy() > 0.01)
        fg = torch.from_numpy(fg > 0) & ~dilate(edges, 6)
        out[f] = fg
    return out


def photo_noise(models, imgs=None, masks=None):
    """-> {model: {"mean": %, file basename: %}}"""
    imgs = imgs or _imgs()
    masks = masks or char_masks(imgs)
    res = {}
    for name in models:
        pred = _pred(name, imgs)
        r = {}
        for f in imgs:
            m = masks[f]
            if m.sum() < 500:
                continue
            r[os.path.basename(f)] = round(100 * hf(norm01(pred[f]))[m].mean().item(), 4)
        res[name] = {"mean": round(float(np.mean(list(r.values()))), 4) if r else None, **r}
    return res


def gt_audit(frames=200, sheet=None, seed=0):
    """GT high-frequency energy on near interiors per dataset (train frames), quantisation, noisiest crops."""
    from .evaluate import interior_noise, prepare_gt
    from .multidata import discover, load_dataset
    rng = np.random.default_rng(seed)
    res, worst = {}, []
    for root in discover(DATA):
        name, tr, te = load_dataset(root)
        if not tr:
            continue
        pick = [tr[i] for i in rng.choice(len(tr), min(frames, len(tr)), replace=False)]
        vals, quant, by_sess = [], [], {}
        for r in pick:
            fid = r["id"]
            try:
                inv = np.load(os.path.join(root, fid + "_invdepth.npy")).astype(np.float32)
            except OSError:
                continue
            vp = os.path.join(root, fid + "_valid.png")
            v = np.asarray(Image.open(vp)) > 127 if os.path.exists(vp) else np.ones(inv.shape, bool)
            if v.ndim == 3:
                v = v[..., 0]
            ti = torch.from_numpy(np.nan_to_num(inv))
            g = prepare_gt(ti, torch.from_numpy(v & np.isfinite(inv) & (inv > 0)))
            _, ng = interior_noise(ti, g)
            if not np.isfinite(ng):
                continue
            reg = g["noise_reg"][0]
            q = len(np.unique(inv[reg.numpy()])) / max(1, int(reg.sum()))
            vals.append(ng)
            quant.append(q)
            sess = r.get("session") or r.get("map") or "?"
            by_sess.setdefault(sess, []).append(ng)
            worst.append((ng, name, root, fid, reg.numpy()))
        if vals:
            res[name] = {"frames": len(vals), "inoise_gt_median": round(float(np.median(vals)), 4),
                         "inoise_gt_p90": round(float(np.percentile(vals, 90)), 4),
                         "distinct_per_px": round(float(np.median(quant)), 3),
                         "worst_sessions": sorted(((round(float(np.median(x)), 4), s, len(x)) for s, x in by_sess.items()
                                                   if len(x) >= 3), reverse=True)[:5]}
            print(name, json.dumps(res[name]), flush=True)
    if sheet:
        gm = sorted([w for w in worst if w[1].startswith("gmod")], key=lambda w: -w[0])[:6]
        _sheet(gm, sheet)
    return res


def _sheet(items, out, crop=256):
    """Per item: colour crop | GT inverse depth crop (contrast-stretched to the crop's 1..99 %) | GT high-frequency x40."""
    import cv2
    tiles = []
    for ng, name, root, fid, reg in items:
        c = np.asarray(Image.open(os.path.join(root, fid + ".png")).convert("RGB"))
        inv = np.nan_to_num(np.load(os.path.join(root, fid + "_invdepth.npy")).astype(np.float32))
        if c.shape[:2] != inv.shape:
            c = cv2.resize(c, inv.shape[::-1], interpolation=cv2.INTER_AREA)
        hfm = hf(torch.from_numpy(inv)).numpy()
        ys, xs = np.nonzero(reg)
        k = int(np.argmax(cv2.blur((hfm * reg).astype(np.float32), (63, 63))[ys, xs]))
        cy, cx = int(np.clip(ys[k], crop // 2, inv.shape[0] - crop // 2)), int(np.clip(xs[k], crop // 2, inv.shape[1] - crop // 2))
        sl = (slice(cy - crop // 2, cy + crop // 2), slice(cx - crop // 2, cx + crop // 2))
        d = inv[sl]
        lo, hi = np.percentile(d[d > 0], [1, 99]) if (d > 0).any() else (0, 1)
        dd = (np.clip((d - lo) / max(hi - lo, 1e-12), 0, 1) * 255).astype(np.uint8)
        dc = cv2.applyColorMap(dd, cv2.COLORMAP_TURBO)[..., ::-1]
        h = (np.clip(hfm[sl] / max(hi - lo, 1e-12) * 40, 0, 1) * 255).astype(np.uint8)
        row = np.concatenate([c[sl], dc, np.repeat(h[..., None], 3, 2)], 1)
        row = cv2.resize(row, (row.shape[1] * 2, row.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
        cv2.putText(row, f"{fid[:60]}  GT HF {ng:.3f}%", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(row)
    if tiles:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        Image.fromarray(np.concatenate(tiles, 0)).save(out, quality=90)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("photos", "audit"))
    ap.add_argument("models", nargs="?", default="v6,da3mono-l")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--json")
    ap.add_argument("--sheet")
    a = ap.parse_args(argv)
    r = photo_noise(a.models.split(",")) if a.cmd == "photos" else gt_audit(a.frames, a.sheet)
    print(json.dumps(r, indent=1))
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
