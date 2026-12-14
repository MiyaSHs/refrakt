# SPDX-License-Identifier: MIT-0
"""Sharpener metrics against ground-truth depth.

  sharpen_metrics.py SOURCE.png PROCESSED.png GT_INVDEPTH.npy [--json]

Regions (from the GT inverse depth, full resolution):
  silhouette band: pixels within 2 px of a depth discontinuity (|log inv-depth| step > 0.15
                   between neighbours);
  interior:        pixels more than 6 px from any discontinuity.
Metrics (luma, 0..255):
  halo      mean over/undershoot in the silhouette band: how far the processed luma leaves
            the source's local [min, max] (5x5). Pure sharpening of edges always adds some;
            a halo-free sharpener keeps this near 0.
  detail    interior high-frequency gain: RMS of (luma - 3x3 box blur) processed / source.
  noise     the same gain in the flattest 30 % of the interior (low source local std):
            amplification of noise / dithering / banding where there is no real detail.
"""
import json
import sys

import numpy as np
from PIL import Image


def luma(path):
    a = np.asarray(Image.open(path).convert("RGB"), np.float32)
    return a @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def box(a, r):
    k = 2 * r + 1
    p = np.pad(a, r, mode="edge")
    c = p.cumsum(0).cumsum(1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def minmax(a, r):
    p = np.pad(a, r, mode="edge")
    h, w = a.shape
    mn = np.full_like(a, np.inf)
    mx = np.full_like(a, -np.inf)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            s = p[dy:dy + h, dx:dx + w]
            mn = np.minimum(mn, s)
            mx = np.maximum(mx, s)
    return mn, mx


def dilate(m, r):
    return minmax(m.astype(np.float32), r)[1] > 0.5


def regions(gt):
    g = np.log(np.maximum(np.nan_to_num(gt, nan=0.0), 1e-6))
    e = np.zeros(g.shape, bool)
    e[:, 1:] |= np.abs(g[:, 1:] - g[:, :-1]) > 0.15
    e[1:, :] |= np.abs(g[1:, :] - g[:-1, :]) > 0.15
    band = dilate(e, 2)
    interior = ~dilate(e, 6)
    return band, interior


def metrics(src, out, gt):
    band, interior = regions(gt)
    mn, mx = minmax(src, 2)
    over = np.maximum(out - mx, 0) + np.maximum(mn - out, 0)
    hs, ho = src - box(src, 1), out - box(out, 1)
    std = np.sqrt(np.maximum(box(src * src, 2) - box(src, 2) ** 2, 0))
    flat = interior & (std <= np.percentile(std[interior], 30))

    def gain(m):
        return float(np.sqrt((ho[m] ** 2).mean() / max((hs[m] ** 2).mean(), 1e-6)))
    return {"halo": float(over[band].mean()), "halo_interior": float(over[interior].mean()),
            "detail": gain(interior), "noise": gain(flat),
            "band_px": int(band.sum()), "interior_px": int(interior.sum())}


if __name__ == "__main__":
    s, o = luma(sys.argv[1]), luma(sys.argv[2])
    m = metrics(s, o, np.load(sys.argv[3]).astype(np.float32))
    print(json.dumps(m) if "--json" in sys.argv else
          "halo %.3f (interior %.3f)  detail x%.3f  noise x%.3f" % (m["halo"], m["halo_interior"], m["detail"], m["noise"]))
