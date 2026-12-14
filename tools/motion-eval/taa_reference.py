# SPDX-License-Identifier: MIT-0
"""CPU re-implementation of effects/temporal/shaders/taa.comp driven by GROUND-TRUTH motion (GMod
reprojection from recorded depth + poses), on the exact hook input frames of a hook_replay.sh run.
Writes a run directory in the same layout (dump/before_NNN.ppm, after_NNN.ppm) so temporal_gt_eval.py
scores it like the real hook runs: it separates blur/flicker of the algorithm itself from blur/flicker
caused by motion errors.

    taa_reference.py --seq SEQ --dataset DS --poses POSES --src RUN_DIR --out OUT_DIR
                     [--weight 0.9] [--gamma 1.25] [--bilinear] [--gt-reject] [--frames N]
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_sheet import ppm  # noqa: E402
from temporal_gt_eval import Seq  # noqa: E402

M = np.array([[0.25, 0.5, 0.25], [0.5, 0.0, -0.5], [-0.25, 0.5, -0.25]], np.float32)


def ycocg(c):
    return c @ M.T


def rgb(y):
    t = y[..., 0] - y[..., 2]
    return np.stack([t + y[..., 1], y[..., 0] + y[..., 2], t - y[..., 1]], -1)


def write_ppm(path, a):
    h, w = a.shape[:2]
    v = (np.clip(a, 0, 1) * 65535 + 0.5).astype(">u2")
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n65535\n".encode())
        f.write(v.tobytes())


def fetch(img, x, y):
    h, w = img.shape[:2]
    return img[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]


def sample(img, xp, yp, bilinear):
    """history at pixel-index coords (xp, yp): bilinear or Catmull-Rom (16 taps, same weights as the shader)."""
    x0 = np.floor(xp).astype(np.int64)
    y0 = np.floor(yp).astype(np.int64)
    fx = (xp - x0)[..., None]
    fy = (yp - y0)[..., None]
    if bilinear:
        a, b = fetch(img, x0, y0), fetch(img, x0 + 1, y0)
        c, d = fetch(img, x0, y0 + 1), fetch(img, x0 + 1, y0 + 1)
        return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy

    def wts(t):
        t2, t3 = t * t, t * t * t
        return [-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1, -1.5 * t3 + 2 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2]

    wx, wy = wts(fx), wts(fy)
    out = 0
    for j in range(4):
        row = 0
        for i in range(4):
            row = row + fetch(img, x0 - 1 + i, y0 - 1 + j) * wx[i]
        out = out + row * wy[j]
    return np.maximum(out, 0)


def box3(a):
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return sum(p[y:y + a.shape[0], x:x + a.shape[1]] for y in range(3) for x in range(3)) / 9.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("seq", "dataset", "poses", "src", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--gt-cache")
    ap.add_argument("--weight", type=float, default=0.9)
    ap.add_argument("--gamma", type=float, default=1.25)
    ap.add_argument("--bilinear", action="store_true")
    ap.add_argument("--gt-reject", action="store_true", help="drop history on GT disocclusions (ideal rejection)")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--sharpen", type=float, default=0.0, help="resolve sharpen strength (output only, not history)")
    a = ap.parse_args(argv)
    seq = Seq(a.seq, a.dataset, a.poses)
    seq.cache = a.gt_cache
    os.makedirs(os.path.join(a.out, "dump"), exist_ok=True)
    srcs = sorted(glob.glob(os.path.join(a.src, "dump", "before_*.ppm")))
    if a.frames:
        srcs = srcs[:a.frames]
    hist, jprev = None, None
    for k, bp in enumerate(srcs):
        cur = ppm(bp)
        j, corr = seq.match(cur)
        h, w = cur.shape[:2]
        if hist is None or corr < 0.98 or not (0 <= j - jprev <= 2):
            res = cur  # reset (first frame / loop wrap)
        elif j == jprev:  # repeated frame: zero motion
            gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            res = blend(cur, sample(hist, gx, gy, a.bilinear), np.full((h, w), a.weight, np.float32), a.gamma)
        else:
            _, valid, disocc, edge, char, xp, yp = seq.gt(j, jprev)
            wgt = np.full((h, w), a.weight, np.float32)
            off = (xp < -0.5) | (xp > w - 0.5) | (yp < -0.5) | (yp > h - 0.5) | ~np.isfinite(xp)
            wgt[off] = 0
            if a.gt_reject:
                wgt[disocc] = 0
            xs = np.nan_to_num(xp, nan=0).astype(np.float32)
            ys = np.nan_to_num(yp, nan=0).astype(np.float32)
            res = blend(cur, sample(hist, xs, ys, a.bilinear), wgt, a.gamma)
        hist, jprev = res, j
        write_ppm(os.path.join(a.out, "dump", f"before_{k:03d}.ppm"), cur)
        write_ppm(os.path.join(a.out, "dump", f"after_{k:03d}.ppm"), sharpen(res, a.sharpen) if a.sharpen else res)
        print(f"{k} seq {j}", flush=True)


def sharpen(c, amount):
    """temporal_resolve.comp: contrast-adaptive 4-neighbour sharpen."""
    p = np.pad(c, ((1, 1), (1, 1), (0, 0)), mode="edge")
    n, s_, e, w = p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, 2:], p[1:-1, :-2]
    lo = np.minimum.reduce([n, s_, e, w, c])
    hi = np.maximum.reduce([n, s_, e, w, c])
    head = np.minimum(lo, 1 - hi) / np.maximum(hi, 1e-4)
    amt = np.sqrt(np.clip(head, 0, 1)) * amount
    return np.maximum(np.clip(c + (c - (n + s_ + e + w) * 0.25) * amt, lo, hi), 0)


def blend(cur, hist_rgb, wgt, gamma):
    """the shader's YCoCg variance clip + luma-weighted blend."""
    c = ycocg(cur)
    mean = box3(c)
    sigma = np.sqrt(np.maximum(box3(c * c) - mean * mean, 0))
    ext = np.maximum(gamma * sigma, 1.0 / 1024)
    hh = ycocg(hist_rgb)
    r = hh - mean
    m = np.max(np.abs(r) / ext, -1, keepdims=True)
    hh = np.where(m > 1, mean + r / np.maximum(m, 1e-9), hh)
    wc = (1 - wgt)[..., None] / (1 + np.maximum(c[..., :1], 0))
    wh = wgt[..., None] / (1 + np.maximum(hh[..., :1], 0))
    res = (c * wc + hh * wh) / np.maximum(wc + wh, 1e-6)
    return np.maximum(rgb(res), 0)


if __name__ == "__main__":
    main()
