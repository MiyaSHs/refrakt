# SPDX-License-Identifier: MIT-0
"""NumPy reference of the depth provider's temporal filter (`[depth] temporal`).

Mirrors providers/depth/shaders/depth_tstats.comp, depth_tsolve.comp, depth_tblend.comp
and depth_temporal_logic.h. Runs at the model (low) resolution once per new refraktd
result:
  1. reproject history (depth, colour guide, sample count) with the motion provider's
     flow sampled at low-res pixel centres (no motion provider: no reprojection)
  2. robust affine alignment of the new prediction to the history (inverse depth drifts
     in scale/shift between single-image predictions): weighted least squares
     hist ~ a*cur + b over stable pixels (history present, colour unchanged, flat depth),
     robust (Cauchy) weights from the previous frame's fit; damped towards identity so the
     range keeps following refraktd's normalisation; scene cut (few stable pixels) ->
     identity + reset
  3. per-pixel blend: w = min(n/(n+1), strength) * colour agreement * depth agreement *
     motion confidence; reset on disocclusion (colour or depth disagree)
"""
import numpy as np

import pipeline as pl


class Params:
    strength = 0.85     # max history weight ([depth] temporal = 0..0.95)
    color_tol = 0.06    # 0..1 max-channel colour difference where history starts to fade
    depth_tol = 0.10    # |aligned cur - hist| where history starts to fade (2x = gone)
    grad_tol = 0.03     # |depth gradient| above which a pixel is not used for alignment
    robust = 0.05       # Cauchy scale of alignment residuals
    damp = 0.1          # pull of (a, b) towards (1, 0) per result
    min_stable = 0.05   # fraction of stable pixels below which the frame is a cut
    max_count = 16.0


def color_agree(d, tol):
    return np.clip(2.0 - d / tol, 0.0, 1.0)


def solve(sums, p, prev_ab):
    """Weighted LS hist ~ a*cur + b from sums (S, Sx, Sy, Sxx, Sxy, N); mirrors depth_tsolve.comp."""
    S, Sx, Sy, Sxx, Sxy, n_stable, n_total = sums
    if n_total <= 0 or n_stable < p.min_stable * n_total or S < 1e-3:
        return 1.0, 0.0, True
    det = S * Sxx - Sx * Sx
    if det < 1e-6 * S * S:  # no depth variation among stable pixels: shift only
        a = 1.0
        b = (Sy - Sx) / S
    else:
        a = (S * Sxy - Sx * Sy) / det
        b = (Sy - a * Sx) / S
    a = min(max(a, 0.67), 1.5)
    b = min(max(b, -0.3), 0.3)
    a = a + (1.0 - a) * p.damp
    b = b * (1.0 - p.damp)
    return a, b, False


class TemporalFilter:
    def __init__(self, params=None):
        self.p = params or Params()
        self.hist = None

    def __call__(self, cur, guide8, mv_full=None, conf_full=None, full_size=None, cut=False):
        p = self.p
        lh, lw = cur.shape
        g = guide8.astype(np.float32) / 255.0
        if self.hist is None or cut:
            self.hist, self.hguide, self.count, self.ab = cur.copy(), g.copy(), np.ones_like(cur), (1.0, 0.0)
            return cur
        # 1. reprojection at low res
        conf = np.ones_like(cur)
        if mv_full is not None:
            H, W = full_size
            ys, xs = np.mgrid[0:lh, 0:lw].astype(np.float32)
            fx = np.clip(((xs + 0.5) * W / lw).astype(np.int32), 0, W - 1)
            fy = np.clip(((ys + 0.5) * H / lh).astype(np.int32), 0, H - 1)
            mv = mv_full[fy, fx] * np.float32([lw / W, lh / H])
            if conf_full is not None:
                conf = np.clip(conf_full[fy, fx], 0, 1)
        else:
            mv = np.zeros((lh, lw, 2), np.float32)
        hist, inside = pl.warp(self.hist, mv, border=0)
        hg, _ = pl.warp(self.hguide, mv, border=0)
        cnt, _ = pl.warp(self.count, mv, border=0)
        hist = np.nan_to_num(hist)
        cdiff = np.abs(g - hg).max(-1)
        ca = color_agree(cdiff, p.color_tol) * inside * conf
        # 2. alignment sums over stable pixels (gradient: central differences, clamped)
        gx = np.abs(np.roll(cur, -1, 1) - np.roll(cur, 1, 1)) * 0.5
        gy = np.abs(np.roll(cur, -1, 0) - np.roll(cur, 1, 0)) * 0.5
        flat = np.maximum(gx, gy) < p.grad_tol
        a0, b0 = self.ab
        r = a0 * cur + b0 - hist
        rw = 1.0 / (1.0 + (r / p.robust) ** 2)
        s = np.where(flat & (cnt > 0.5), ca * rw, 0.0)
        stable = (s > 0.25).sum()
        sums = (s.sum(), (s * cur).sum(), (s * hist).sum(), (s * cur * cur).sum(), (s * cur * hist).sum(), stable,
                cur.size)
        a, b, is_cut = solve(sums, p, self.ab)
        if is_cut:
            self.hist, self.hguide, self.count, self.ab = cur.copy(), g.copy(), np.ones_like(cur), (1.0, 0.0)
            return cur
        self.ab = (a, b)
        # 3. blend
        c = np.clip(a * cur + b, 0.0, 1.0)
        da = np.clip(2.0 - np.abs(c - hist) / p.depth_tol, 0.0, 1.0)
        agree = ca * da
        n = cnt * agree
        w = np.minimum(n / (n + 1.0), p.strength)
        out = c + (hist - c) * w
        self.hist = out.astype(np.float32)
        self.hguide = g
        self.count = np.minimum(n + 1.0, p.max_count).astype(np.float32)
        return self.hist
