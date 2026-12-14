#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""HUD ground truth from injector pre-UI dumps (REFRAKT_DUMP with the pre-UI grab on).

Each dump dir holds preui_pre.png (S: frame before the UI draws) and preui_final.png (F: final frame).
GT alpha = per-pixel lower bound of the UI alpha (same formula as layer/shaders/hud_split.comp).
Writes DUMP/gt_alpha.png per dump; with --mask, scores hud_mask.npy of the same dump (the mask must
have been computed on F, i.e. REFRAKT_PREUI_K forced so effects still saw the final frame).

usage: hud_gt_injector.py DUMPS_DIR [--eps 1.5] [--skip N]
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image


def alpha_min(f, s, eps):
    d = f - s
    room = np.where(d > 0, 1.0 - s, s)
    a = np.where(room > 1e-4, np.minimum(np.abs(d) / np.maximum(room, 1e-4), 1.0), 1.0)
    a = np.where(np.abs(d) <= eps, 0.0, a)
    return a.max(-1)


def tone_fit(f, s):
    """Per-channel S -> F LUT (mean of F per S level, refit on inliers), as hud_split.comp modes 2/3."""
    out = s.copy()
    keep = np.ones(s.shape[:2], bool)
    for it in range(2):
        luts = []
        for c in range(3):
            b = np.clip(np.rint(s[..., c] * 255), 0, 255).astype(int)
            n = np.bincount(b[keep], minlength=256)
            sm = np.bincount(b[keep], weights=f[..., c][keep], minlength=256)
            ok = n >= 3
            x = np.arange(256)
            lut = np.interp(x, x[ok], sm[ok] / n[ok]) if ok.any() else x / 255.0
            luts.append(lut)
        out = np.stack([luts[c][np.clip(np.rint(s[..., c] * 255), 0, 255).astype(int)] for c in range(3)], -1)
        keep = (np.abs(f - out) <= 12 / 255).all(-1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dumps")
    ap.add_argument("--eps", type=float, default=2.5)
    ap.add_argument("--no-tone", action="store_true", help="no global S -> F tone fit")
    ap.add_argument("--skip", type=int, default=0, help="ignore dumps before this frame")
    a = ap.parse_args()
    rows = []
    for d in sorted(glob.glob(os.path.join(a.dumps, "*"))):
        pre, fin = os.path.join(d, "preui_pre.png"), os.path.join(d, "preui_final.png")
        if not (os.path.exists(pre) and os.path.exists(fin)):
            continue
        if int(d.rsplit("_f", 1)[-1]) < a.skip:
            continue
        s = np.asarray(Image.open(pre).convert("RGB"), np.float32) / 255
        f = np.asarray(Image.open(fin).convert("RGB"), np.float32) / 255
        if not a.no_tone:
            s = tone_fit(f, s)
        gt = alpha_min(f, s, a.eps / 255)
        Image.fromarray((gt * 255).astype(np.uint8)).save(os.path.join(d, "gt_alpha.png"))
        row = {"dump": os.path.basename(d), "gt_share": float((gt > 0.03).mean())}
        mp = os.path.join(d, "hud_mask.npy")
        if os.path.exists(mp):
            m = np.load(mp).astype(np.float32)
            m = m[..., 0] if m.ndim == 3 else m
            if m.shape != gt.shape:
                m = np.asarray(Image.fromarray(m).resize(gt.shape[::-1], Image.BILINEAR))
            g = gt >= 0.5
            mb = m >= 0.5
            row["precision"] = float((mb & g).sum() / max(mb.sum(), 1))
            row["recall"] = float((mb & g).sum() / max(g.sum(), 1))
            row["mask_share"] = float(mb.mean())
        rows.append(row)
    for r in rows:
        print(json.dumps(r))
    if rows and "precision" in rows[0]:
        print(json.dumps({k: float(np.mean([r[k] for r in rows])) for k in ("gt_share", "precision", "recall")}))


if __name__ == "__main__":
    main()
