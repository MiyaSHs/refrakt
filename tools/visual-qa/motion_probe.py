# SPDX-License-Identifier: MIT-0
"""Decode tools/visual-qa/fx/MotionProbe.fx dumps (moving-capture check of the
shared .fx motion textures). Per dump: the true global shift between prev.png
and source.png (prev = cur + d, px), the motion provider's median (px) and the
UV deltas the probe read from texMotionVectors / Deferred::MotionVectorsTex /
MotVectTexVort, converted back to px (8-bit output: ~0.08 px steps), plus the
calibration strip (expect 0.25 / 0.5 / 0.75).

usage: tools/visual-qa/static.sh -v -s 45 ... CLIP fx:<root>/MotionProbe.fx:MotionProbe OUT
         (QA_KEEP_DUMPS=1 QA_DUMP_EVERY=20, REFRAKT_SHADER_DIR with this fx/ dir linked in)
       motion_probe.py OUT/dumps
"""
import os
import sys

import numpy as np
from PIL import Image

K = 100.0  # MOTION_PROBE_SCALE


def shift(cur, prev, r=10):
    best = None
    a = cur[40:-40, 40:-40]
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            b = prev[40 + dy:prev.shape[0] - 40 + dy, 40 + dx:prev.shape[1] - 40 + dx]
            e = float(np.abs(a - b).mean())
            if best is None or e < best[0]:
                best = (e, dx, dy)
    return best


def main(d):
    for n in sorted(os.listdir(d)):
        p = os.path.join(d, n)
        if not os.path.exists(os.path.join(p, "processed.png")):
            continue
        cur = np.asarray(Image.open(os.path.join(p, "source.png")).convert("L"), np.float32)
        prev = np.asarray(Image.open(os.path.join(p, "prev.png")).convert("L"), np.float32)
        H, W = cur.shape
        e, dx, dy = shift(cur, prev)
        pm = ("-", "-")
        if os.path.exists(os.path.join(p, "motion.npy")):
            mv = np.load(os.path.join(p, "motion.npy")).astype(np.float32)
            pm = (round(float(np.median(mv[..., 0])), 2), round(float(np.median(mv[..., 1])), 2))
        out = np.asarray(Image.open(os.path.join(p, "processed.png")).convert("RGB"), np.float32) / 255.0
        yb = int(H * 0.92)
        cal = [round(float(np.median(out[yb + 10:, int(W * f), 0])), 3) for f in (1 / 6, 1 / 2, 5 / 6)]
        probe = []
        for i in range(3):
            reg = out[50:yb - 10, int(W * i / 3) + 20:int(W * (i + 1) / 3) - 20]
            probe.append((round(float((np.median(reg[..., 0]) - 0.5) / K * W), 2),
                          round(float((np.median(reg[..., 1]) - 0.5) / K * H), 2)))
        print(f"{n:>12} true={(dx, dy)} err={e:.2f} provider_px={pm} "
              f"probe_px[texMV,Deferred,Vort]={probe} cal={cal}")


if __name__ == "__main__":
    main(sys.argv[1])
