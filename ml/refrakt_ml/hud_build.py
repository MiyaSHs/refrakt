# SPDX-License-Identifier: MIT-0
"""Build a HUD mask from the data: pixels whose colour stays nearly constant across many frames from different
scenes (per-pixel max - min over ~200 frames spread over the whole dataset), or that carry a strong edge in
>= 40 % of those frames (blended or changing HUD: bars, text, minimap), are HUD. Dilated by a few pixels,
written to ~/.cache/refrakt/train-multi/hud/<set>.png (255 = HUD), which qa_masks.hud_mask() prefers over the
capture's hud.png. Streams one frame at a time (running min / max only).

    python -m refrakt_ml.hud_build --names palworld,cp2077,tf2 [--frames 200] [--range 14] [--dilate 3]
"""
import argparse
import os

import numpy as np
from PIL import Image

OUT = os.path.expanduser("~/.cache/refrakt/train-multi/hud")


def build(root, frames=200, rng_thr=14.0, dilate=3, scale=2):
    from scipy.ndimage import binary_dilation, binary_opening
    from .data import load_meta
    ids = sorted(r["id"] for r in load_meta(root) if os.path.exists(os.path.join(root, r["id"] + ".png")))
    ids = [ids[i] for i in np.linspace(0, len(ids) - 1, min(frames, len(ids))).round().astype(int)]
    from scipy.ndimage import binary_closing
    lo = hi = cnt = None
    n = 0
    for i in ids:
        try:
            im = Image.open(os.path.join(root, i + ".png")).convert("RGB")
        except OSError:
            continue
        W, H = im.size
        x = np.asarray(im.resize((W // scale, H // scale), Image.BOX), np.int16)
        y = x.mean(-1)
        g = np.zeros(y.shape, bool)  # strong local edge (HUD text / icon outlines)
        g[:, 1:] |= np.abs(np.diff(y, axis=1)) > 24
        g[1:, :] |= np.abs(np.diff(y, axis=0)) > 24
        if lo is None:
            lo, hi, cnt = x.copy(), x.copy(), np.zeros(y.shape, np.int32)
        elif x.shape != lo.shape:
            continue
        else:
            np.minimum(lo, x, out=lo)
            np.maximum(hi, x, out=hi)
        cnt += g
        n += 1
    # opaque static HUD: colour constant; blended / changing HUD (bars, text, minimap): an edge at the same
    # pixel in >= 40 % of frames from different scenes (scene edges almost never repeat that often)
    static = ((hi - lo).max(-1) < rng_thr) | (cnt >= 0.4 * n)
    static = binary_opening(static, iterations=1) | (cnt >= 0.6 * n)
    static = binary_closing(static, iterations=4)  # fill text boxes / icons between their edges
    m = binary_dilation(static, iterations=dilate)
    big = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST))
    return big, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=os.path.expanduser("~/.cache/refrakt/datasets"))
    ap.add_argument("--names", default="palworld,cp2077,tf2")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--range", type=float, default=14.0, help="max - min below this (0..255, any channel) = static")
    ap.add_argument("--dilate", type=int, default=3)
    ap.add_argument("--max-share", type=float, default=0.15)
    ap.add_argument("--write", action="store_true", help="write the masks (else only report and preview)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for name in a.names.split(","):
        root = os.path.join(a.datasets, name)
        m, n = build(root, a.frames, a.range, a.dilate)
        share = (m > 0).mean()
        ok = share <= a.max_share
        prev = os.path.join(OUT, f"{name}_preview.jpg")
        # preview: a sample frame with the mask in red
        from .data import load_meta
        rid = load_meta(root)[len(load_meta(root)) // 2]["id"]
        f = np.asarray(Image.open(os.path.join(root, rid + ".png")).convert("RGB"), np.float32)
        if f.shape[:2] == m.shape:
            f[m > 0] = f[m > 0] * 0.4 + np.array([255, 0, 0]) * 0.6
        Image.fromarray(f.astype(np.uint8)).resize((960, round(960 * f.shape[0] / f.shape[1]))).save(prev, quality=85)
        print(f"{name}: {n} frames, HUD share {100 * share:.1f} % ({'ok' if ok else 'TOO LARGE, not written'}), preview {prev}", flush=True)
        if a.write and ok:
            Image.fromarray(m).save(os.path.join(OUT, name + ".png"))


if __name__ == "__main__":
    main()
