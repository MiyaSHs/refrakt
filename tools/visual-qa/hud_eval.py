# SPDX-License-Identifier: MIT-0
"""Scores HUD masks against a ground-truth alpha (hud_synth.py clip, or the
injector's pre-UI vs final frames).

usage: hud_eval.py GT_ALPHA.png DUMPS_DIR [--dyn DYN.png] [--skip SECONDS] [--json OUT.json]
       DUMPS_DIR: REFRAKT_DUMP dumps (QA_KEEP_DUMPS=1 of static.sh), each with hud_mask.npy.

Metrics (per dump, then the median over dumps after --skip frames of warm-up):
  precision      mask > 0.5 pixels that lie on the HUD (GT alpha > 0.02)
  recall_solid   GT alpha >= 0.5 pixels covered by mask > 0.5
  recall_any     GT alpha > 0.02 pixels covered by mask > 0.5
  recall_opaque  GT alpha >= 0.9 (text, icons, outlines; not translucent panels)
  halo_px        "no-fx halo": soft mask weight on scene pixels within 8 px of the HUD
                 divided by the HUD outline length = mean width (px) of the ring the
                 effects skip around HUD elements
  far_fp_pct     % of scene pixels farther than 8 px from the HUD with mask > 0.5
  edge_mae       mean |mask - alpha| over the 3 px band around HUD edges (feathering)
  flicker        mean |mask_t - mask_t-1| over HUD +- 8 px between consecutive dumps
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage


def load_mask(path, shape):
    m = np.load(path).astype(np.float32)
    if m.ndim == 3:
        m = m[..., 0]
    if m.shape != shape:  # half-res mask: bilinear like the effects' linear sampler
        zy, zx = shape[0] / m.shape[0], shape[1] / m.shape[1]
        m = ndimage.zoom(m, (zy, zx), order=1, mode="nearest", grid_mode=True)
    return np.clip(m, 0, 1)


def score(m, a, valid, ring8, band3, outline_len):
    hud = (a > 0.02) & valid
    solid = (a >= 0.5) & valid
    scene = (a <= 0.02) & valid
    mb = (m > 0.5) & valid
    tp = (mb & hud).sum()
    r = {
        "precision": float(tp / max(mb.sum(), 1)),
        "recall_solid": float((mb & solid).sum() / max(solid.sum(), 1)),
        "recall_any": float(tp / max(hud.sum(), 1)),
        "recall_opaque": float((mb & (a >= 0.9) & valid).sum() / max(((a >= 0.9) & valid).sum(), 1)),
        "halo_px": float((m * (scene & ring8)).sum() / max(outline_len, 1)),
        "far_fp_pct": float(100.0 * (mb & scene & ~ring8).sum() / max((scene & ~ring8).sum(), 1)),
        "edge_mae": float(np.abs(m - a)[band3 & valid].mean()),
    }
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("alpha")
    ap.add_argument("dumps")
    ap.add_argument("--dyn")
    ap.add_argument("--skip", type=int, default=180, help="ignore dumps of frames below this")
    ap.add_argument("--json")
    a = ap.parse_args()
    alpha = np.asarray(Image.open(a.alpha)).astype(np.float32) / 255.0
    valid = np.ones_like(alpha, bool)
    if a.dyn:
        valid &= np.asarray(Image.open(a.dyn)) < 128
    hud = alpha > 0.02
    dist_out = ndimage.distance_transform_edt(~hud)
    dist_in = ndimage.distance_transform_edt(hud)
    ring8 = (dist_out > 0) & (dist_out <= 8)
    band3 = (dist_out <= 3) & (dist_in <= 3)
    outline = hud & ~ndimage.binary_erosion(hud)
    outline_len = int((outline & valid).sum())
    dirs = []
    for d in sorted(glob.glob(os.path.join(a.dumps, "*"))):
        info = os.path.join(d, "info.json")
        if os.path.isfile(os.path.join(d, "hud_mask.npy")) and os.path.isfile(info):
            fr = json.load(open(info)).get("frame", 0)
            if fr >= a.skip:
                dirs.append((fr, d))
    dirs.sort()
    rows, prev, flick = [], None, []
    near = (dist_out <= 8) & valid
    for fr, d in dirs:
        m = load_mask(os.path.join(d, "hud_mask.npy"), alpha.shape)
        rows.append(score(m, alpha, valid, ring8, band3, outline_len))
        if prev is not None:
            flick.append(float(np.abs(m - prev)[near].mean()))
        prev = m
    if not rows:
        raise SystemExit("no dumps with hud_mask.npy")
    keys = rows[0].keys()
    med = {k: float(np.median([r[k] for r in rows])) for k in keys}
    med["flicker"] = float(np.median(flick)) if flick else 0.0
    med["dumps"] = len(rows)
    print(" ".join(f"{k}={v:.4g}" for k, v in med.items()))
    if a.json:
        json.dump({"median": med, "per_dump": rows}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
