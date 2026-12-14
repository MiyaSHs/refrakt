# SPDX-License-Identifier: MIT-0
"""Score a source_session.sh QA run (configs noaa / old / new, REFRAKT_DUMP bursts <cfg>_static@N, <cfg>_pan@N):
shimmer, ghosting and stability sheets, short GIFs and GPU ms (docs/injector.md "Camera jitter", Source).

    python3 tools/motion-eval/source_jitter_qa.py RUN_DIR OUT_DIR [--title T] [--crop x,y,w,h]

Metrics (8-bit levels, lower is better unless noted):
  static shimmer  mean |P_t - P_t+1| on edge pixels (top 10 % gradient of the burst's mean source), still camera
  static aliasing mean |P - box3(P)| - same for the source on edges: residual stair-stepping vs the unfiltered input
                  (negative = smoother than the source)
  pan instability mean |P_t - warp(P_t-1, motion_t)| on pixels whose motion confidence >= 0.5 (camera-explained),
                  minus the same for the source (what the AA adds or removes); motion = each config's own provider
  pan ghosting    mean |P_t - S_t| on pixels where the source itself changed a lot after motion compensation
                  (|S_t - warp(S_t-1)| > 24: disocclusions, characters, viewmodel): history dragged into new content
  detail          mean |laplacian(P)| / mean |laplacian(S)| over the pan (1 = as sharp as the input; higher is better)
GPU ms from stats_<cfg>.json (dlss_dlaa effect / total).
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def rgb(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float32)


def burst(run, tag):
    ds = sorted(d for d in glob.glob(os.path.join(run, "dump", f"*_{tag}_*")) if os.path.isdir(d))
    ds.sort(key=lambda d: int(re.search(r"_(\d+)$", d).group(1)))
    return ds


def warp(img, mv):
    h, w = img.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    X, Y = xs + mv[..., 0], ys + mv[..., 1]
    out = np.stack([ndimage.map_coordinates(img[..., c], [Y, X], order=1, mode="nearest") for c in range(3)], -1)
    inside = (X >= 0) & (X <= w - 1) & (Y >= 0) & (Y <= h - 1)
    return out, inside


def lap(x):
    g = x.mean(-1)
    return np.abs(ndimage.laplace(g))


def static_metrics(ds):
    P = [rgb(os.path.join(d, "processed.png")) for d in ds]
    S = [rgb(os.path.join(d, "source.png")) for d in ds]
    ms = np.mean(S, 0).mean(-1)
    gr = np.hypot(ndimage.sobel(ms, 0), ndimage.sobel(ms, 1))
    edge = gr > np.percentile(gr, 90)
    sh = np.mean([np.abs(P[i] - P[i + 1]).mean(-1)[edge].mean() for i in range(len(P) - 1)])
    shs = np.mean([np.abs(S[i] - S[i + 1]).mean(-1)[edge].mean() for i in range(len(S) - 1)])
    box = lambda x: ndimage.uniform_filter(x, (3, 3, 1))
    al = np.mean([np.abs(p - box(p)).mean(-1)[edge].mean() - np.abs(s - box(s)).mean(-1)[edge].mean()
                  for p, s in zip(P, S)])
    return {"static_shimmer": float(sh), "static_shimmer_source": float(shs), "static_aliasing": float(al)}


def pan_metrics(ds):
    inst, inst_s, ghost, det = [], [], [], []
    prevP = prevS = None
    for d in ds:
        P, S = rgb(os.path.join(d, "processed.png")), rgb(os.path.join(d, "source.png"))
        mvp, cfp = os.path.join(d, "motion.npy"), os.path.join(d, "motion.2.npy")
        det.append(lap(P).mean() / max(lap(S).mean(), 1e-6))
        if prevP is not None and os.path.exists(mvp):
            mv = np.load(mvp).astype(np.float32)[..., :2]
            if mv.shape[:2] != P.shape[:2]:
                prevP = None
                continue
            conf = np.load(cfp).astype(np.float32)[..., 0] if os.path.exists(cfp) else np.ones(P.shape[:2], np.float32)
            wp, inside = warp(prevP, mv)
            ws, _ = warp(prevS, mv)
            ok = inside & (conf >= 0.5)
            ep, es = np.abs(P - wp).mean(-1), np.abs(S - ws).mean(-1)
            if ok.any():
                inst.append(ep[ok].mean())
                inst_s.append(es[ok].mean())
            new = inside & (es > 24)
            if new.sum() > 200:
                ghost.append(np.abs(P - S).mean(-1)[new].mean())
        prevP, prevS = P, S
    r = {"detail": float(np.mean(det))}
    if inst:
        r["pan_instability"] = float(np.mean(inst) - np.mean(inst_s))
        r["pan_instability_source"] = float(np.mean(inst_s))
    if ghost:
        r["pan_ghosting"] = float(np.mean(ghost))
    return r


def gif(ds, out, crop, label):
    fr = []
    for d in ds:
        im = Image.open(os.path.join(d, "processed.png")).convert("RGB")
        if crop:
            x, y, w, h = crop
            im = im.crop((x, y, x + w, y + h))
        im = im.resize((im.width // 2 * 2 // 2, im.height // 2 * 2 // 2)) if im.width > 960 else im
        ImageDraw.Draw(im).text((6, 6), label, fill=(255, 255, 0))
        fr.append(im)
    if fr:
        fr[0].save(out, save_all=True, append_images=fr[1:], duration=120, loop=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--title", default="")
    ap.add_argument("--crop", default="")
    ap.add_argument("--configs", default="noaa,old,new")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    crop = tuple(int(v) for v in a.crop.split(",")) if a.crop else None
    res = {}
    for c in a.configs.split(","):
        st, pn = burst(a.run, c + "_static"), burst(a.run, c + "_pan")
        r = {}
        if len(st) >= 2:
            r.update(static_metrics(st))
        if len(pn) >= 2:
            r.update(pan_metrics(pn))
            gif(pn, os.path.join(a.out, f"{a.title}_{c}_pan.gif"), crop, f"{a.title} {c}")
        if len(st) >= 2:
            gif(st, os.path.join(a.out, f"{a.title}_{c}_static.gif"), crop, f"{a.title} {c} static")
        sp = os.path.join(a.run, f"stats_{c}.json")
        if os.path.exists(sp):
            s = json.load(open(sp))
            g = s.get("gpu_ms", {})
            r["gpu_total_ms"] = g.get("total") if isinstance(g, dict) else s.get("gpu_ms_total")
            eff = s.get("gpu_ms_effects", s.get("effects", {}))
            if isinstance(eff, dict):
                r["gpu_effects_ms"] = eff
            r["jitter_source"] = s.get("jitter_source")
            r["motion_source"] = s.get("motion_source")
        r["frames"] = [len(st), len(pn)]
        res[c] = r
    json.dump(res, open(os.path.join(a.out, f"{a.title}_metrics.json"), "w"), indent=1)
    # sheet: a static crop and a pan crop per config + the numbers
    cs = [c for c in a.configs.split(",") if burst(a.run, c + "_pan")]
    if cs:
        tiles = []
        for c in cs:
            st, pn = burst(a.run, c + "_static"), burst(a.run, c + "_pan")
            row = []
            for ds in (st[-1:], pn[len(pn) // 2:len(pn) // 2 + 1]):
                if not ds:
                    continue
                im = Image.open(os.path.join(ds[0], "processed.png")).convert("RGB")
                if crop:
                    x, y, w, h = crop
                    im = im.crop((x, y, x + w, y + h))
                else:
                    im = im.resize((im.width // 2, im.height // 2))
                row.append(im)
            tiles.append((c, row))
        tw = max(sum(im.width for im in r) for _, r in tiles)
        th = max(r[0].height for _, r in tiles if r)
        sheet = Image.new("RGB", (tw, (th + 70) * len(tiles)), (20, 20, 20))
        dr = ImageDraw.Draw(sheet)
        for k, (c, row) in enumerate(tiles):
            x = 0
            for im in row:
                sheet.paste(im, (x, k * (th + 70) + 70))
                x += im.width
            r = res[c]
            txt = f"{a.title} {c}: " + "  ".join(
                f"{n} {r[n]:.3f}" for n in ("static_shimmer", "static_aliasing", "pan_instability", "pan_ghosting",
                                             "detail", "gpu_total_ms") if isinstance(r.get(n), (int, float)))
            dr.text((8, k * (th + 70) + 8), txt, fill=(255, 255, 255))
            dr.text((8, k * (th + 70) + 30), f"jitter: {r.get('jitter_source')}  motion: {r.get('motion_source')}",
                    fill=(200, 200, 200))
        sheet.save(os.path.join(a.out, f"{a.title}_sheet.png"))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
