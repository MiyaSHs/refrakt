# SPDX-License-Identifier: MIT-0
"""Generic "visible but not in depth" check (translucent hair / skins, glass, foliage cards, particles,
holograms that do not write depth), without model masks. Report only: nothing is dropped.

Per frame, at 1/4 resolution, streaming one frame at a time (low RAM):

* edge_nodepth: share of strong colour silhouettes (gradient of the blurred colour image, so fine texture does
  not count) on valid depth that have no depth discontinuity within 3 px. A visible object missing from depth
  draws a silhouette over smooth background depth.
* sky_clutter: share of engine sky / far-plane pixels (invalid depth touching the top border, eroded by 2 px)
  with a strong colour gradient. Real sky is smooth; leaves, hair, particles or glass in front of it are not.

Decals, painted lines and hard shadows also give colour edges without depth edges, so compare a set with
the others and look at the examples rather than reading one number.

    python -m refrakt_ml.qa_translucent [--per-set 200] [--out ~/.cache/refrakt/train-multi/qa-translucent]
"""
import argparse
import json
import os

import numpy as np
from PIL import Image


def _grad(x):
    gx = np.zeros_like(x)
    gy = np.zeros_like(x)
    gx[:, 1:-1] = (x[:, 2:] - x[:, :-2]) / 2
    gy[1:-1] = (x[2:] - x[:-2]) / 2
    return np.sqrt(gx * gx + gy * gy)


def _dilate(m, r):
    from scipy.ndimage import binary_dilation
    return binary_dilation(m, iterations=r)


def frame_scores(root, fid, hud=None, s=4):
    from scipy.ndimage import binary_erosion, gaussian_filter
    from .qa_masks import sky_mask
    stem = os.path.join(root, fid)
    inv = np.asarray(np.load(stem + "_invdepth.npy", mmap_mode="r")[::s, ::s], np.float32)
    H, W = inv.shape
    rgb = np.asarray(Image.open(stem + ".png").convert("RGB").resize((W, H), Image.BILINEAR), np.float32) / 255
    v = inv > 0
    if os.path.exists(stem + "_valid.png"):
        vm = np.asarray(Image.open(stem + "_valid.png").resize((W, H), Image.NEAREST)) > 0
        v &= vm
    if hud is not None:
        hud = np.asarray(Image.fromarray(hud).resize((W, H), Image.NEAREST)) > 0
    sky = sky_mask(v, hud)
    blur = np.stack([gaussian_filter(rgb[..., c], 1.5) for c in range(3)], -1)
    cg = np.sqrt(sum(_grad(blur[..., c]) ** 2 for c in range(3)))
    raw_g = _grad(rgb.mean(-1))
    ld = np.log(np.where(v, 1 / np.maximum(inv, 1e-12), 1.0))
    dg = _grad(ld)
    vi = binary_erosion(v, iterations=3)
    dedge = _dilate((dg > 0.05) & v, 3) | _dilate(~v, 3)  # depth discontinuity or the edge of valid depth
    strong = (cg > 0.06) & vi
    nodepth = strong & ~dedge
    se = binary_erosion(sky, iterations=2)
    out = {"edge_nodepth": float(nodepth.sum() / max(strong.sum(), 1)), "strong_px": int(strong.sum()),
           "sky": float(sky.mean()), "sky_clutter": float((raw_g[se] > 0.04).mean()) if se.sum() > 200 else float("nan")}
    return out, (rgb, ld, v, nodepth, se & (raw_g > 0.04))


def panel(rgb, ld, v, nodepth, clutter, title_h=0):
    import matplotlib.cm as cm
    d = np.where(v, ld, np.nan)
    lo, hi = np.nanpercentile(d, 1), np.nanpercentile(d, 99)
    dv = cm.turbo(np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1))[..., :3]
    dv[~v] = 0
    ov = rgb * 0.5
    ov[nodepth] = [1, 0, 0]
    ov[clutter] = [0, 0.6, 1]
    return (np.concatenate([rgb, dv, ov], 1) * 255).astype(np.uint8)


def main():
    from .multidata import discover, load_meta
    from .badframes import bad_ids
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=os.path.expanduser("~/.cache/refrakt/datasets"))
    ap.add_argument("--names")
    ap.add_argument("--per-set", type=int, default=200)
    ap.add_argument("--edge-thr", type=float, default=0.5, help="frame suspicious when edge_nodepth above this")
    ap.add_argument("--sky-thr", type=float, default=0.05, help="... or sky_clutter above this")
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/refrakt/train-multi/qa-translucent"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    for root in discover(a.datasets, a.names.split(",") if a.names else None):
        name = os.path.basename(os.path.normpath(root))
        bad = bad_ids(name)
        ids = [r["id"] for r in load_meta(root) if r["id"] not in bad
               and os.path.exists(os.path.join(root, r["id"] + "_invdepth.npy"))]
        ids.sort()
        if len(ids) > a.per_set:
            ids = [ids[i] for i in np.linspace(0, len(ids) - 1, a.per_set).round().astype(int)]
        from .qa_masks import hud_mask
        hm = hud_mask(root, 1080, 1920)
        hud = (hm * 255).astype(np.uint8) if hm is not None else None
        per = {}
        for fid in ids:
            try:
                per[fid] = frame_scores(root, fid, hud)[0]
            except (OSError, ValueError) as e:
                print(f"skip {fid}: {e}", flush=True)
        en = np.array([p["edge_nodepth"] for p in per.values()])
        sc = np.array([p["sky_clutter"] for p in per.values()])
        susp = {f: p for f, p in per.items() if p["edge_nodepth"] > a.edge_thr or (p["sky_clutter"] > a.sky_thr)}
        summary[name] = {"frames": len(per), "suspicious": len(susp), "rate": round(len(susp) / max(len(per), 1), 3),
                         "edge_nodepth_p50": round(float(np.median(en)), 3), "edge_nodepth_p90": round(float(np.percentile(en, 90)), 3),
                         "sky_clutter_p50": round(float(np.nanmedian(sc)), 3) if np.isfinite(sc).any() else None,
                         "sky_clutter_p90": round(float(np.nanpercentile(sc, 90)), 3) if np.isfinite(sc).any() else None}
        json.dump({"summary": summary[name], "frames": per}, open(os.path.join(a.out, name + ".json"), "w"))
        top = sorted(per, key=lambda f: -(per[f]["edge_nodepth"] + 2 * np.nan_to_num(per[f]["sky_clutter"])))[:4]
        rows = [panel(*frame_scores(root, f, hud)[1]) for f in top]
        w = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 4), (0, w - r.shape[1]), (0, 0))) for r in rows]
        Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(a.out, name + "_top.jpg"), quality=85)
        print(name, json.dumps(summary[name]), "top:", top, flush=True)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
