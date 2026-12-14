# SPDX-License-Identifier: MIT-0
"""NumPy reference of providers/depth/shaders/depth_upsample.comp (upsample + depth refine
+ confidence). Returns (depth, confidence) at the colour image's resolution."""
import numpy as np

EDGE_EXTEND = 1.0  # RefineSettings::extend (depth_temporal_logic.h)
EDGE_EXTEND_FAR = 1.0  # RefineSettings::extendFar


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def near_far(depth_low, radius):
    """depth_nearfar.comp: max / min of the low-res depth over a (2r+1)^2 window (r in low-res texels)."""
    import cv2
    k = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    d = depth_low.astype(np.float32)
    return cv2.dilate(d, k, borderType=cv2.BORDER_REPLICATE), cv2.erode(d, k, borderType=cv2.BORDER_REPLICATE)


def refine_upsample(color01, depth_low, guide_low8, refine=1.0, edge_tol=0.02, sigma_s=1.0, sigma_r=0.08,
                    edge_radius=0, edge_extend=EDGE_EXTEND, edge_extend_far=EDGE_EXTEND_FAR):
    """edge_radius (low-res texels, 0 = off): the near / far layer depths come from a wider window than the
    4x4 footprint, so a model ramp of 2-3 texels snaps to its plateaus instead of mid-ramp values; the
    extension past the footprint's own extremes is capped at edge_extend x its spread (a third layer
    farther out in the window must not be pulled in)."""
    H, W = color01.shape[:2]
    lh, lw = depth_low.shape
    gl = guide_low8.astype(np.float32) / 255.0
    g = np.clip(color01, 0, 1)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    lx = (xs + 0.5) * lw / W - 0.5
    ly = (ys + 0.5) * lh / H - 0.5
    bx, by = np.floor(lx).astype(np.int32), np.floor(ly).astype(np.int32)
    is2, ir2 = 0.5 / sigma_s**2, 0.5 / sigma_r**2
    dq, ws, wb, cq = [], [], [], []
    for j in range(-1, 3):
        for i in range(-1, 3):
            qx, qy = bx + i, by + j
            cx, cy = np.clip(qx, 0, lw - 1), np.clip(qy, 0, lh - 1)
            o2 = (qx - lx) ** 2 + (qy - ly) ** 2
            c = gl[cy, cx]
            dc = c - g
            s = np.exp(-o2 * is2)
            cq.append(c)
            dq.append(depth_low[cy, cx])
            ws.append(s)
            wb.append(s * np.exp(-(dc * dc).sum(-1) * ir2))
    dq, ws, wb, cq = np.stack(dq), np.stack(ws), np.stack(wb), np.stack(cq)
    sw = wb.sum(0)
    d = np.where(sw > 1e-5, (wb * dq).sum(0) / np.maximum(sw, 1e-12), dq[5])
    inner = ws > 0.2
    dmin = np.where(inner, dq, 1e9).min(0)
    dmax = np.where(inner, dq, -1e9).max(0)
    spread = dmax - dmin
    edge = smoothstep(edge_tol, 2 * edge_tol, spread)
    mid = 0.5 * (dmin + dmax)
    half = np.maximum(0.5 * spread, 1e-6)
    tN = np.clip((dq - mid) / half, 0, 1) ** 4 * inner  # weight towards the nearest taps
    tF = np.clip((mid - dq) / half, 0, 1) ** 4 * inner  # ... and the farthest
    wN, wF = (ws * tN).sum(0), (ws * tF).sum(0)
    cN = ((ws * tN)[..., None] * cq).sum(0) / np.maximum(wN, 1e-6)[..., None]
    cF = ((ws * tF)[..., None] * cq).sum(0) / np.maximum(wF, 1e-6)[..., None]
    b = wb + 1e-4 * ws
    dN = (b * tN * dq).sum(0) / np.maximum((b * tN).sum(0), 1e-9)
    dF = (b * tF * dq).sum(0) / np.maximum((b * tF).sum(0), 1e-9)
    wspread = spread
    if edge_radius > 0:
        wmax, wmin = near_far(depth_low, int(edge_radius))
        # the 2x2 taps around the pixel
        cy = [np.clip(by + j, 0, lh - 1) for j in (0, 0, 1, 1)]
        cx = [np.clip(bx + i, 0, lw - 1) for i in (0, 1, 0, 1)]
        nmax = np.max([wmax[y, x] for y, x in zip(cy, cx)], 0)
        nmin = np.min([wmin[y, x] for y, x in zip(cy, cx)], 0)
        dN = np.maximum(dN, np.minimum(nmax, dmax + edge_extend * spread))
        dF = np.minimum(dF, np.maximum(nmin, dmin - edge_extend_far * spread))
        wspread = nmax - nmin
    eN = ((g - cN) ** 2).sum(-1)
    eF = ((g - cF) ** 2).sum(-1)
    pn = eF / np.maximum(eN + eF, 1e-6)
    psharp = smoothstep(0.3, 0.7, pn)
    sep = ((cN - cF) ** 2).sum(-1)
    separable = smoothstep(0.0005, 0.005, sep)
    snapped = dF + (dN - dF) * psharp
    k = np.clip(refine, 0, 1) * separable * edge
    if edge_radius > 0:  # hard step: colour picks a layer outright, else the model's 50 % crossing
        by_colour = separable >= 0.5
        pick = np.where(by_colour, (pn >= 0.5).astype(np.float32), (d >= 0.5 * (dN + dF)).astype(np.float32))
        snapped = dF + (dN - dF) * pick
        slope = smoothstep(2.0, 3.0, wspread / np.maximum(spread, 1e-6))
        k = np.clip(refine, 0, 1) * edge * np.where(by_colour, 1.0, 1.0 - slope)
    d = np.where(edge > 0, d + (snapped - d) * k, d)
    amb = 1 - np.abs(2 * pn - 1)
    conf = np.where(edge > 0, 1 - edge * np.maximum(1 - separable, amb * amb), 1.0)
    c4 = cq[[5, 6, 9, 10]]
    tex = (c4.max(0) - c4.min(0)).max(-1)
    conf = conf * (0.85 + 0.15 * smoothstep(0.004, 0.03, tex))
    return d.astype(np.float32), conf.astype(np.float32)
