# SPDX-License-Identifier: MIT-0
"""refrakt_ssgi objective check (docs/ssgi.md test plan 6): AO / GI computed on
estimated (v6) depth against the same effect on the frame's real engine depth.

Inputs are static.sh output dirs whose processed.png is an AO debug view (grey,
1 = unoccluded: refrakt_ssgi debug 9 or 1, refrakt_gtao debug 1) or the GI debug
view (refrakt_ssgi debug 10, sRGB-encoded added light).

  ssgi_compare.py [--gi] --valid VALID.png --depth REAL.npy AI_DIR REAL_DIR

Prints (AO, in points = AO x 100):
  err     mean |AO_ai - AO_real|
  dark    % of pixels more than 15 points darker than real (too dark)
  light   % of pixels more than 15 points lighter than real
  edge    mean error within +-4 px of real depth jumps; flat = elsewhere
GI: mean |GI_ai - GI_real| as % of the mean real GI brightness (linear light).
Sky / invalid real depth is excluded. --json prints one JSON line.
"""
import argparse
import json

import cv2
import numpy as np


def load_grey(path, gi):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise SystemExit(f"cannot read {path}")
    im = im[..., :3][..., ::-1].astype(np.float32) / (65535.0 if im.dtype == np.uint16 else 255.0)
    if gi:  # sRGB-encoded -> linear luma
        lin = np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)
        return lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return im.mean(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gi", action="store_true")
    ap.add_argument("--valid", required=True)
    ap.add_argument("--depth", required=True, help="real depth .npy (engine format, 0 = sky)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("ai")
    ap.add_argument("real")
    a = ap.parse_args()
    A = load_grey(a.ai + "/processed.png", a.gi)
    R = load_grey(a.real + "/processed.png", a.gi)
    H, W = A.shape
    v = cv2.imread(a.valid, cv2.IMREAD_GRAYSCALE)
    v = cv2.resize(v, (W, H), interpolation=cv2.INTER_NEAREST) > 127
    d = cv2.resize(np.load(a.depth).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    v &= d > 0.02
    lg = np.log(np.maximum(d, 1e-6))
    jump = np.zeros_like(v)
    jump[:, 1:] |= np.abs(lg[:, 1:] - lg[:, :-1]) > 0.1
    jump[1:, :] |= np.abs(lg[1:, :] - lg[:-1, :]) > 0.1
    band = cv2.dilate(jump.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    e = A - R
    if a.gi:
        m = max(float(R[v].mean()), 1e-6)
        res = {"gi_err_pct": 100 * float(np.abs(e[v]).mean()) / m, "gi_real_mean": float(R[v].mean()),
               "gi_ai_mean": float(A[v].mean()),
               "gi_edge_pct": 100 * float(np.abs(e[v & band]).mean()) / m,
               "gi_flat_pct": 100 * float(np.abs(e[v & ~band]).mean()) / m}
    else:
        res = {"err": 100 * float(np.abs(e[v]).mean()), "dark": 100 * float((e[v] < -0.15).mean()),
               "light": 100 * float((e[v] > 0.15).mean()), "edge": 100 * float(np.abs(e[v & band]).mean()),
               "flat": 100 * float(np.abs(e[v & ~band]).mean()), "ao_real": 100 * float(R[v].mean()),
               "ao_ai": 100 * float(A[v].mean())}
    if a.json:
        print(json.dumps(res))
    else:
        print("  ".join(f"{k} {v:.2f}" for k, v in res.items()))


if __name__ == "__main__":
    main()
