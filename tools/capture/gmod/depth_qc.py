# SPDX-License-Identifier: MIT-0
"""Depth-vs-scene checks for GMod frames, from the Lua shot record (lua_shots.jsonl).

1. Character check: every spawned model's in-frame bone points (u, v, view z) are compared with the depth
   buffer. A bone whose pixel shows depth much farther than the bone (or no depth at all) means the model was
   drawn without writing depth (translucent / ignorez materials). A model with > MISS_FRAC of its bones like
   that is "missing from depth".
2. Map surfaces: a 96x54 trace grid (world, brush glass, prop collision hulls) is compared with the depth buffer.
   A cell whose trace hit is much closer than the depth means a drawn surface that wrote no depth (glass,
   translucent props); those cells (dilated by one) become invalid in _valid.png.
"""
import numpy as np

MISS_FRAC = 0.5
MIN_BONES = 6
MIN_EXTENT_PX = 40  # tiny far-away models: bone pixels fall beside sub-pixel limbs


def _uv_px(u, v, w, h):
    x = int(round((u + 1) / 2 * (w - 1)))
    y = int(round((1 - v) / 2 * (h - 1)))
    return min(max(x, 0), w - 1), min(max(y, 0), h - 1)


def model_check(inv, bp, scale=1.0):
    """-> (n bones in frame, n missing). inv: (h, w) inverse depth, 0 = none."""
    h, w = inv.shape
    n = miss = 0
    for u, v, z in bp:
        x, y = _uv_px(u, v, w, h)
        win = inv[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
        m = float(np.max(win))  # nearest surface in a 3x3 window (thin limbs)
        n += 1
        if m <= 0 or 1.0 / m > z + 20.0 * scale + 0.05 * z:
            miss += 1
    return n, miss


def grid_check(inv, grid, edge_px=3):
    """-> boolean (h, w) mask of pixels to invalidate, fraction of cells flagged."""
    h, w = inv.shape
    gx, gy = grid["gx"], grid["gy"]
    zt = np.array([float(t) for t in grid["z"].split(",")], np.float32).reshape(gy, gx)
    ys = ((np.arange(gy) + 0.5) / gy * h).astype(int).clip(0, h - 1)
    xs = ((np.arange(gx) + 0.5) / gx * w).astype(int).clip(0, w - 1)
    # nearest depth within +-r px of the cell centre: at depth edges the trace ray and the sampled pixel can fall
    # on opposite sides of the edge (sub-pixel offset); that is not glass
    r = edge_px
    c = np.zeros((gy, gx), np.float32)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            c = np.maximum(c, np.asarray(inv[np.ix_((ys + dy).clip(0, h - 1), (xs + dx).clip(0, w - 1))], np.float32))
    with np.errstate(divide="ignore"):
        zd = np.where(c > 0, 1.0 / np.maximum(c, 1e-12), np.inf)
    bad = (zt > 0) & (zd > zt * 1.15 + 8.0)
    frac = float(bad.mean())
    if bad.any():  # dilate by one cell
        b = bad.copy()
        b[1:] |= bad[:-1]; b[:-1] |= bad[1:]
        b[:, 1:] |= b[:, :-1].copy(); b[:, :-1] |= b[:, 1:].copy()
        bad = b
    cy, cx = -(-h // gy), -(-w // gx)
    mask = np.repeat(np.repeat(bad, cy, axis=0), cx, axis=1)[:h, :w]
    return mask, frac


def frame_qc(inv, shot):
    """-> dict with per-model miss fractions, missing model paths, glass mask and fraction (mask may be None)."""
    res = {"models": [], "missing": [], "glass_frac": None}
    for m in shot.get("models", []):
        bp = m.get("bp") or []
        n, miss = model_check(inv, bp, m.get("scale", 1) or 1) if bp else (0, 0)
        if n and (max(b[1] for b in bp) - min(b[1] for b in bp)) / 2 * inv.shape[0] < MIN_EXTENT_PX:
            n = 0  # too small on screen to judge
        f = miss / n if n else None
        res["models"].append(None if f is None else round(f, 3))
        if n >= MIN_BONES and f > MISS_FRAC:
            res["missing"].append(m["mdl"])
    mask = None
    if shot.get("grid"):
        mask, res["glass_frac"] = grid_check(inv, shot["grid"])
        res["glass_frac"] = round(res["glass_frac"], 4)
    return res, mask


def probe_check(inv, probes):
    """Geometry without depth, from the 15 Lua probes every frame has (old frames too): a probe whose world
    trace hit sits much closer than the depth buffer (or where there is no depth) means the copied depth is not
    the drawn scene (wrong pass: 3D skybox, opaque-only part). Characters only make depth closer, never farther.
    -> (n usable probes, n bad)."""
    h, w = inv.shape
    n = bad = 0
    for pr in probes or []:
        if not pr.get("hit") or pr.get("sky") or not pr.get("world") or pr.get("z", 0) <= 0:
            continue
        x, y = _uv_px(pr["u"], pr["v"], w, h)
        m = float(inv[y, x])
        n += 1
        if m <= 0 or 1.0 / m > pr["z"] * 1.15 + 8.0:
            bad += 1
    return n, bad


def probes_bad(n, bad):
    return bad >= 2 or (n and bad / n >= 0.25)
