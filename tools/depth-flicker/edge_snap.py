# SPDX-License-Identifier: MIT-0
"""Depth edge snapping v2 QA (roadmap: depth edge snapping): silhouettes of estimated depth show a
band of mid depth between a character and the background (model blurs the step over a few low-res texels).

Subcommands (root ~/.cache/refrakt/edge-snap, override with EDGE_SNAP_ROOT):
  prep  [--n 24]          pick test frames with exact depth (synth-maps test, synth-posed test, GMod hero-test),
                          write frames/<sc>/{color_1080,color_2160}.png, real.npy + valid.png (ao_halo.py format),
                          gt.npy (raw inverse depth, 1080), mask.png (synth character mask), and the model output
                          pred/<model>/<sc>.npy (518x294, refraktd min/max normalisation) for v6, B, E@15k, DA3
  ramp                    ramp width of each model at GT silhouettes, in low-res texels (10..90 % of the step)
  post RUN_TAG ...        metrics on the post-mode output of refrakt-ss-eval runs (runs/<tag>/<res>/<model>/):
                          intermediate-depth share, edge position error, AO halo, parallax rubber sheet, thin parts
  sheets BEFORE AFTER     turbo depth crops before/after + AO only -> $REFRAKT_QA_DIR/edge-snap/
Models run on CPU (ONNX) or the GPU in bf16 with a small footprint (students ~0.2 GB, DA3MONO-L ~1 GB).
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "visual-qa"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ml"))
import pipeline as pl  # noqa: E402

ROOT = os.environ.get("EDGE_SNAP_ROOT", os.path.expanduser("~/.cache/refrakt/edge-snap"))
DATA = os.path.expanduser("~/.cache/refrakt/datasets")
EXP = os.path.expanduser("~/.cache/refrakt/train-multi/exp")
MODELS = {"v6": "onnx:refrakt-depth-v6", "B": f"ckpt:{EXP}/base-B/student.pt", "E15k": f"ckpt:{EXP}/base-E/step15000.pt",
          "DA3": "zoo:da3mono-l"}
LW, LH = 518, 294  # model size for 16:9 (pipeline.model_size_for)
JUMP = 0.3  # log inverse depth jump that counts as a silhouette (ratio 1.35, as ao_halo.py)
RATIO = 40.0


def frame_ids(n):
    """-> [(scene, dataset, id)] n per set, evenly spaced over the sorted test ids."""
    out = []
    for tag, ds, ok in (("maps", "synth-maps", lambda r: r.get("split") == "test"),
                        ("posed", "synth-posed", lambda r: r.get("split") == "test"),
                        ("hero", "gmod-anime", lambda r: r.get("eval_set") == "hero-test" and not r.get("depth_bad")
                         and r.get("valid_frac", 1) > 0.9)):
        ids = sorted(r["id"] for r in map(json.loads, open(os.path.join(DATA, ds, "meta.jsonl"))) if ok(r))
        pick = [ids[int(i)] for i in np.linspace(0, len(ids) - 1, n)]
        out += [(f"{tag}-{k:02d}", ds, i) for k, i in enumerate(pick)]
    return out


def load(ds, fid):
    from refrakt_ml.sample_io import read_invdepth, read_rgb
    stem = os.path.join(DATA, ds, fid)
    c = read_rgb(stem).astype(np.float32) / 255
    d = read_invdepth(stem, mmap=False)
    vp = stem + "_valid.png"
    v = cv2.imread(vp, 0) > 127 if os.path.exists(vp) else np.ones(d.shape, bool)
    mp = stem + "_mask.png"
    m = cv2.imread(mp, 0) > 0 if os.path.exists(mp) else None
    return c, d, v & np.isfinite(d) & (d > 0), m


def engine_format(d, valid):
    p99 = np.percentile(d[valid], 99)
    s = np.where(valid, d / max(p99, 1e-12), 0.0)
    return np.clip((s - 1.0 / RATIO) / (1.0 - 1.0 / RATIO), 0, 1).astype(np.float32)


def predictor(spec):
    kind, arg = spec.split(":", 1)
    if kind == "onnx":
        dm = pl.Daemon(arg)
        return lambda g: dm.raw(g)
    import torch
    from refrakt_ml.data import normalize
    if kind == "ckpt":
        from refrakt_ml.student import load_student
        m = load_student(arg, "cuda")[0]
    else:
        from refrakt_ml.da3 import load as da3
        m = da3(arg, "cuda")

    @torch.inference_mode()
    def f(g):
        x = normalize(torch.from_numpy(g).cuda().permute(2, 0, 1).float()[None] / 255)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = m(x)[0]
        return y.float().reshape(LH, LW).cpu().numpy()
    return f


def cmd_prep(a):
    frames = frame_ids(a.n)
    for sc, ds, fid in frames:
        o = os.path.join(ROOT, "frames", sc)
        if os.path.exists(os.path.join(o, "meta.json")):
            continue
        os.makedirs(o, exist_ok=True)
        c, d, v, m = load(ds, fid)
        up = cv2.INTER_CUBIC if c.shape[1] < 1920 else cv2.INTER_AREA
        c1 = np.clip(cv2.resize(c, (1920, 1080), interpolation=up), 0, 1)
        c4 = np.clip(cv2.resize(c, (3840, 2160), interpolation=cv2.INTER_CUBIC), 0, 1)
        cv2.imwrite(os.path.join(o, "color_1080.png"), (c1[..., ::-1] * 255 + 0.5).astype(np.uint8))
        cv2.imwrite(os.path.join(o, "color_2160.png"), (c4[..., ::-1] * 255 + 0.5).astype(np.uint8))
        d1 = cv2.resize(d, (1920, 1080), interpolation=cv2.INTER_NEAREST)
        v1 = cv2.resize(v.astype(np.uint8), (1920, 1080), interpolation=cv2.INTER_NEAREST) > 0
        np.save(os.path.join(o, "gt.npy"), np.where(v1, d1, 0).astype(np.float32))
        np.save(os.path.join(o, "real.npy"), engine_format(d1, v1))
        cv2.imwrite(os.path.join(o, "valid.png"), v1.astype(np.uint8) * 255)
        if m is not None:
            cv2.imwrite(os.path.join(o, "mask.png"),
                        cv2.resize(m.astype(np.uint8), (1920, 1080), interpolation=cv2.INTER_NEAREST) * 255)
        cv2.imwrite(os.path.join(o, "guide.png"), pl.downscale(c1, LW, LH)[..., ::-1])
        json.dump({"dataset": ds, "id": fid, "src": list(c.shape[:2])}, open(os.path.join(o, "meta.json"), "w"))
        print("frame", sc, ds, fid, flush=True)
    for name in a.models.split(","):
        pd = os.path.join(ROOT, "pred", name)
        os.makedirs(pd, exist_ok=True)
        todo = [sc for sc, _, _ in frames if not os.path.exists(os.path.join(pd, sc + ".npy"))]
        if not todo:
            continue
        f = predictor(MODELS[name])
        for sc in todo:
            g = cv2.imread(os.path.join(ROOT, "frames", sc, "guide.png"))[..., ::-1].copy()
            y = f(g)
            lo, hi = float(np.nanmin(y)), float(np.nanmax(y))  # refraktd normalisation (first result: raw min/max)
            np.save(os.path.join(pd, sc + ".npy"), np.clip((y - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32))
        print("pred", name, len(todo), flush=True)
        del f
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass


def scenes():
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "frames", "*")))


# ---------------------------------------------------------------- silhouettes + profiles
def silhouette_profiles(gt, valid, flat_px, max_n=600, seed=0):
    """GT silhouettes with flat GT on both sides for flat_px pixels along the scan axis.
    -> list of (axis, y, x, sign): the step lies between (y, x) and the next pixel along axis
    (axis 1 = x, 0 = y); sign +1 when the next pixel is the near (foreground) side."""
    lg = np.log(np.maximum(gt, 1e-9))
    H, W = gt.shape
    out = []
    for ax in (0, 1):
        a, b = (lg[:-1], lg[1:]) if ax == 0 else (lg[:, :-1], lg[:, 1:])
        va = (valid[:-1] & valid[1:]) if ax == 0 else (valid[:, :-1] & valid[:, 1:])
        dd = b - a
        ys, xs = np.nonzero(va & (np.abs(dd) > JUMP))
        for y, x in zip(ys, xs):
            s = 1 if dd[y, x] > 0 else -1
            if ax == 1:
                lo, hi = x - flat_px + 1, x + 1 + flat_px
                if lo < 0 or hi > W:
                    continue
                seg, vs = lg[y, lo:hi], valid[y, lo:hi]
            else:
                lo, hi = y - flat_px + 1, y + 1 + flat_px
                if lo < 0 or hi > H:
                    continue
                seg, vs = lg[lo:hi, x], valid[lo:hi, x]
            if not vs.all():
                continue
            l, r = seg[:flat_px], seg[flat_px:]
            if np.abs(l - l[-1]).max() < 0.05 and np.abs(r - r[0]).max() < 0.05:
                out.append((ax, y, x, s))
    rng = np.random.default_rng(seed)
    if len(out) > max_n:
        out = [out[i] for i in sorted(rng.choice(len(out), max_n, replace=False))]
    return out


def sample_line(img, ax, y, x, t, scale_lr):
    """Bilinear samples of img (low-res grid when scale_lr) along the axis through the full-res step
    between pixel (y, x) and the next one; t = offsets in output units (low-res texels or full-res px)."""
    H, W = img.shape
    if scale_lr:
        e = ((x + 1) if ax == 1 else (y + 1)) * (W if ax == 1 else H) / (1920 if ax == 1 else 1080) - 0.5
        o = ((y + 0.5) if ax == 1 else (x + 0.5)) * (H if ax == 1 else W) / (1080 if ax == 1 else 1920) - 0.5
    else:
        e = ((x + 1) if ax == 1 else (y + 1)) - 0.5
        o = y if ax == 1 else x
    p = e + t
    if ax == 1:
        mx, my = p, np.full_like(p, o)
    else:
        mx, my = np.full_like(p, o), p
    return cv2.remap(img.astype(np.float32), mx.astype(np.float32)[None], my.astype(np.float32)[None],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]


def ramp_stats(pred, gt, valid):
    """-> widths (texels, 10..90 %), centre offsets (texels, + = into the background) per usable silhouette."""
    flat = int(round(5 * 1920 / LW))  # GT flat over 5 low-res texels on both sides
    t = np.arange(-6, 6.001, 0.05)
    w, off = [], []
    for ax, y, x, s in silhouette_profiles(gt, valid, flat):
        p = sample_line(pred, ax, y, x, t * s, True)  # t > 0: towards the near side
        pN, pF = np.median(p[(t >= 4) & (t <= 5)]), np.median(p[(t <= -4) & (t >= -5)])
        if pN - pF < 0.04:  # not separated at all (2 x edge_tol): not a ramp-width question
            continue
        f = (p - pF) / (pN - pF)
        core = (t > -4) & (t < 4)
        w.append(0.05 * ((f > 0.1) & (f < 0.9) & core).sum())
        # 50 % crossing nearest the GT edge
        c = np.nonzero(core[:-1] & (np.sign(f[:-1] - 0.5) != np.sign(f[1:] - 0.5)))[0]
        if len(c):
            k = c[np.argmin(np.abs(t[c]))]
            df = f[k + 1] - f[k]
            off.append(-(t[k] + 0.05 * float(np.clip((0.5 - f[k]) / df if df else 0.5, 0, 1))))
    return np.array(w), np.array(off)


def cmd_ramp(a):
    res = {}
    for name in a.models.split(","):
        per = {}
        for sc in scenes():
            fr = os.path.join(ROOT, "frames", sc)
            gt = np.load(os.path.join(fr, "gt.npy"))
            pred = np.load(os.path.join(ROOT, "pred", name, sc + ".npy"))
            w, o = ramp_stats(pred, gt, gt > 0)
            per.setdefault(sc.split("-")[0], ([], []))
            per[sc.split("-")[0]][0].append(w)
            per[sc.split("-")[0]][1].append(o)
        for ds, (ws, os_) in per.items():
            w, o = np.concatenate(ws), np.concatenate(os_)
            r = {"n": int(len(w)), "p10": float(np.percentile(w, 10)), "p25": float(np.percentile(w, 25)),
                 "median": float(np.median(w)), "p75": float(np.percentile(w, 75)), "p90": float(np.percentile(w, 90)),
                 "mean": float(w.mean()), "gt2": float(100 * (w > 2).mean()), "gt3": float(100 * (w > 3).mean()),
                 "offset_median": float(np.median(o)) if len(o) else float("nan")}
            res[f"{name}/{ds}"] = r
            print(f"{name:5s} {ds:6s} n={r['n']:6d} width p10 {r['p10']:.2f} p25 {r['p25']:.2f} median {r['median']:.2f} "
                  f"p75 {r['p75']:.2f} p90 {r['p90']:.2f} mean {r['mean']:.2f}  >2 {r['gt2']:.0f}% >3 {r['gt3']:.0f}%  "
                  f"centre offset {r['offset_median']:+.2f} (+ = into BG)", flush=True)
    json.dump(res, open(os.path.join(ROOT, "ramp.json"), "w"), indent=1)


# ---------------------------------------------------------------- post-mode metrics
_CACHE = {}


def cached(key, fn):
    if key not in _CACHE:
        _CACHE[key] = fn()
    return _CACHE[key]


def edge_metrics(out, gt, valid, scale, key=None):
    """out: post-mode depth (working res), gt at 1080; scale = working px per 1080 px.
    -> dict(n, inter_px (intermediate px per silhouette), inter_share, pos_err px (1080 units), ...)"""
    lr = 1920 / LW  # 1080p px per low-res texel
    flat = int(round(4 * lr))
    band = 2.5 * lr  # px (1080) each side
    K = int(round(4 * lr * scale))
    t = (np.arange(-K, K) + 0.5) / scale  # 1080 px units, one sample per working-res pixel centre
    inter, tot, perr, n, ns = 0, 0, [], 0, 0
    profs = cached(("prof", key), lambda: silhouette_profiles(gt, valid, flat, max_n=400)) if key else \
        silhouette_profiles(gt, valid, flat, max_n=400)
    for ax, y, x, s in profs:
        Y, X = (y + 0.5) * scale - 0.5, (x + 0.5) * scale - 0.5
        if ax == 1:
            e = (x + 1) * scale - 0.5
            mx, my = e + t * s * scale, np.full_like(t, Y)
        else:
            e = (y + 1) * scale - 0.5
            mx, my = np.full_like(t, X), e + t * s * scale
        p = cv2.remap(out, mx.astype(np.float32)[None], my.astype(np.float32)[None], cv2.INTER_NEAREST,
                      borderMode=cv2.BORDER_REPLICATE)[0]
        pN = np.median(p[t >= 3.2 * lr])
        pF = np.median(p[t <= -3.2 * lr])
        st = pN - pF
        if st < 0.04:
            ns += 1
            continue
        n += 1
        b = np.abs(t) <= band
        mid = (np.abs(p - pN) > 0.15 * st) & (np.abs(p - pF) > 0.15 * st) & b
        inter += mid.sum() / scale
        tot += b.sum()
        f = (p - pF) / st
        c = np.nonzero(b[:-1] & (np.sign(f[:-1] - 0.5) != np.sign(f[1:] - 0.5)))[0]
        if len(c):
            k = c[np.argmin(np.abs(t[c]))]
            df = f[k + 1] - f[k]
            perr.append(abs(t[k] + (t[k + 1] - t[k]) * float(np.clip((0.5 - f[k]) / df if df else 0.5, 0, 1))))
        else:
            perr.append(band)
    return dict(n=n, not_sep=ns, inter_px=inter / max(n, 1), inter_share=100 * inter * scale / max(tot, 1),
                perr=perr)


def rubber(out, gt, valid, scale, shift=0.02):
    """Parallax check: re-project by a small horizontal camera shift (disparity = shift * width * normalised
    inverse depth). Neighbour pairs whose disparity differs by 0.5..2 px are drawn as a stretched 'rubber
    sheet' (a renderer cuts the mesh at bigger jumps and inpaints the hole). Counted in a band of 12 px (1080)
    around GT silhouettes. -> stretched px per silhouette pixel (1080 units)."""
    H, W = out.shape
    disp = out * shift * W
    dx = np.abs(np.diff(disp, axis=1))
    sheet = np.where((dx > 0.5) & (dx <= 2.0), dx, 0.0)
    lg = np.log(np.maximum(gt, 1e-9))
    sil = np.zeros_like(valid)
    sil[:, 1:] |= (np.abs(np.diff(lg, axis=1)) > JUMP) & valid[:, 1:] & valid[:, :-1]
    band = cv2.dilate(sil.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    if scale != 1:
        band = cv2.resize(band.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    return float(sheet[band[:, 1:]].sum() / scale / max(sil[:, 1:].sum(), 1))


def thin_parts(out, gt, valid, mask, scale):
    """Synth character mask: thin parts (width < ~2 low-res texels) = mask minus its opening. Share of thin
    pixels whose post-mode depth is closer to the GT foreground than to the background next to it (after a
    per-frame affine fit of the output to the GT inverse depth)."""
    from scipy.ndimage import distance_transform_edt
    k = int(round(2 * 1920 / LW)) | 1
    thin = mask & ~(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN,
                                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0)
    thin &= valid
    if thin.sum() < 50:
        return None
    o = cv2.resize(out, (1920, 1080), interpolation=cv2.INTER_AREA) if scale != 1 else out
    v = valid & (gt > 0)
    A = np.stack([o[v], np.ones(v.sum())], 1)
    ab = np.linalg.lstsq(A, gt[v], rcond=None)[0]
    oa = o * ab[0] + ab[1]
    _, idx = distance_transform_edt(mask | ~valid, return_indices=True)
    bg = gt[idx[0], idx[1]]
    fg = gt
    keep = np.abs(oa - fg) < np.abs(oa - bg)
    return float(100 * keep[thin].mean()), int(thin.sum())


def run_dirs(tag):
    return sorted(glob.glob(os.path.join(ROOT, "runs", tag, "*", "*")))


def find(run, sc, kind):
    f = sorted(glob.glob(os.path.join(run, f"*_{sc}_depth.npy" if kind == "depth" else f"*_{sc}.npy")))
    return np.load(f[-1]).astype(np.float32) if f else None


def cmd_post(a):
    import ao_halo
    ao_halo.S = ROOT
    res = {}
    for tag in a.tags:
        for run in run_dirs(tag):
            res_, model = run.split(os.sep)[-2:]
            agg = {}
            for sc in scenes():
                d = find(run, sc, "depth")
                if d is None:
                    continue
                fr = os.path.join(ROOT, "frames", sc)
                gt = np.load(os.path.join(fr, "gt.npy"))
                valid = gt > 0
                scale = d.shape[1] / 1920
                ds = sc.split("-")[0]
                g = agg.setdefault(ds, {"inter_px": [], "inter_share": [], "perr": [], "rubber": [], "halo": [],
                                        "crease": [], "thin": [], "n": 0})
                em = edge_metrics(d, gt, valid, scale, key=sc)
                if em["n"]:
                    g["inter_px"].append(em["inter_px"])
                    g["inter_share"].append(em["inter_share"])
                    g["perr"] += em["perr"]
                    g["n"] += em["n"]
                g["rubber"].append(rubber(d, gt, valid, scale))
                ao = find(run, sc, "ao")
                if ao is not None:
                    if scale != 1:
                        ao = cv2.resize(ao, (1920, 1080), interpolation=cv2.INTER_AREA)
                    m = cached(("ao", sc), lambda: ao_halo.masks(sc))
                    r = ao_halo.metrics(np.clip(ao, 0, 1), m)
                    if np.isfinite(r["halo"]):
                        g["halo"].append(r["halo"])
                    if np.isfinite(r["crease"]):
                        g["crease"].append(r["crease"])
                mp = os.path.join(fr, "mask.png")
                if os.path.exists(mp):
                    t = thin_parts(d, gt, valid, cv2.imread(mp, 0) > 0, scale)
                    if t:
                        g["thin"].append(t[0])
            for ds, g in agg.items():
                pe = np.array(g["perr"])
                r = {"edges": g["n"], "inter_share": float(np.mean(g["inter_share"])), "inter_px": float(np.mean(g["inter_px"])),
                     "perr_median": float(np.median(pe)) if len(pe) else float("nan"),
                     "perr_mean": float(pe.mean()) if len(pe) else float("nan"),
                     "perr_gt2": float(100 * (pe > 2).mean()) if len(pe) else float("nan"),
                     "rubber": float(np.mean(g["rubber"])), "halo": float(np.mean(g["halo"])) if g["halo"] else float("nan"),
                     "crease": float(np.mean(g["crease"])) if g["crease"] else float("nan"),
                     "thin_keep": float(np.mean(g["thin"])) if g["thin"] else float("nan")}
                key = f"{tag}/{res_}/{model}/{ds}"
                res[key] = r
                print(f"{key:34s} edges {r['edges']:5d} inter {r['inter_share']:5.1f}% ({r['inter_px']:4.1f} px) "
                      f"pos err med {r['perr_median']:4.2f} mean {r['perr_mean']:4.2f} px >2px {r['perr_gt2']:4.1f}%  "
                      f"rubber {r['rubber']:5.2f}  AO halo {r['halo']:5.2f} crease {r['crease']:5.2f}  thin kept {r['thin_keep']:5.1f}%",
                      flush=True)
    json.dump(res, open(os.path.join(ROOT, f"post_{'_'.join(a.tags)}.json"), "w"), indent=1)


# ---------------------------------------------------------------- sheets
def turbo(d, lo, hi):
    return cv2.applyColorMap((np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def cmd_sheets(a):
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    for res_ in ("1080", "2160"):
        for model in a.models.split(","):
            rb = os.path.join(ROOT, "runs", a.before, res_, model)
            ra = os.path.join(ROOT, "runs", a.after, res_, model)
            if not os.path.isdir(rb) or not os.path.isdir(ra):
                continue
            rows = []
            for sc in a.scenes.split(","):
                db, da = find(rb, sc, "depth"), find(ra, sc, "depth")
                ab, aa = find(rb, sc, "ao"), find(ra, sc, "ao")
                if db is None or da is None:
                    continue
                col = cv2.imread(os.path.join(ROOT, "frames", sc, f"color_{res_}.png"))
                gt = np.load(os.path.join(ROOT, "frames", sc, "gt.npy"))
                s = db.shape[1] / 1920
                lg = np.log(np.maximum(gt, 1e-9))
                sil = np.zeros(gt.shape, np.float32)
                sil[:, 1:] += np.abs(np.diff(lg, axis=1)) > JUMP
                sil[1:] += np.abs(np.diff(lg, axis=0)) > JUMP
                hs = cv2.boxFilter(sil, -1, (160, 160))
                cy, cx = np.unravel_index(np.argmax(hs), hs.shape)
                ch, cw = int(180 * s), int(320 * s)  # 1:1 crop at the working res
                y0 = int(np.clip(cy * s - ch // 2, 0, db.shape[0] - ch))
                x0 = int(np.clip(cx * s - cw // 2, 0, db.shape[1] - cw))
                cs = (slice(y0, y0 + ch), slice(x0, x0 + cw))
                lo, hi = np.percentile(db[cs], 1), np.percentile(db[cs], 99)
                aoim = lambda x: cv2.cvtColor((np.clip(x[cs], 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)  # noqa: E731
                tiles = [col[cs], turbo(db[cs], lo, hi), turbo(da[cs], lo, hi)]
                if ab is not None and aa is not None:
                    tiles += [aoim(ab), aoim(aa)]
                tiles = [cv2.resize(t, (640, 360), interpolation=cv2.INTER_NEAREST) for t in tiles]
                names = ["colour", "depth before", "depth after", "AO only before", "AO only after"]
                for t, nm in zip(tiles, names):
                    cv2.putText(t, f"{sc} {nm}" if nm == "colour" else nm, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(t, f"{sc} {nm}" if nm == "colour" else nm, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (255, 255, 255), 2, cv2.LINE_AA)
                rows.append(np.hstack(tiles))
            if rows:
                p = os.path.join(out, f"{model}_{res_}.jpg")
                cv2.imwrite(p, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
                print(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep")
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--models", default="v6,B,E15k,DA3")
    p = sp.add_parser("ramp")
    p.add_argument("--models", default="v6,B,E15k,DA3")
    p = sp.add_parser("post")
    p.add_argument("tags", nargs="+")
    p = sp.add_parser("sheets")
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--models", default="v6,B,E15k,DA3")
    p.add_argument("--scenes", default="posed-03,posed-11,maps-05,maps-17,hero-02,hero-09")
    p.add_argument("--out", default=os.path.join(os.environ.get("REFRAKT_QA_DIR") or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "refrakt", "qa"), "edge-snap"))
    a = ap.parse_args()
    {"prep": cmd_prep, "ramp": cmd_ramp, "post": cmd_post, "sheets": cmd_sheets}[a.cmd](a)


if __name__ == "__main__":
    main()
