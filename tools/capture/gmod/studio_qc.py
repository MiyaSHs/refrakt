# SPDX-License-Identifier: MIT-0
"""Per-pixel analytic depth of the studio enclosure (QC for studio frames).

The capture Lua logs the enclosure plates in camera coordinates (x right, y up, z forward) with the frame's
tan(half fov) tx/ty. For every pixel the expected view depth is the nearest plate hit along the pixel ray;
outside the characters (bone-projected boxes, padded) the captured depth must match it.
"""
import numpy as np

TOL = 0.03  # relative depth tolerance


def analytic_depth(studio, h, w):
    """-> (h, w) float32 view-space depth of the nearest plate (nan where no plate covers the pixel)."""
    tx, ty = studio["tx"], studio["ty"]
    u = (np.arange(w, dtype=np.float32) + 0.5) / w * 2 - 1
    v = 1 - (np.arange(h, dtype=np.float32) + 0.5) / h * 2
    dx = (u * tx)[None, :].repeat(h, 0)
    dy = (v * ty)[:, None].repeat(w, 1)
    best = np.full((h, w), np.inf, np.float32)
    for pl in studio["planes"]:
        P, N = np.array(pl["P"], np.float32), np.array(pl["N"], np.float32)
        den = dx * N[0] + dy * N[1] + N[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (P @ N) / den
        ok = (np.abs(den) > 1e-4) & (t > 4)
        if pl.get("hw"):
            a1, a2 = np.array(pl["a1"], np.float32), np.array(pl["a2"], np.float32)
            qx, qy, qz = dx * t - P[0], dy * t - P[1], t - P[2]
            ok &= (np.abs(qx * a1[0] + qy * a1[1] + qz * a1[2]) < pl["hw"])
            ok &= (np.abs(qx * a2[0] + qy * a2[1] + qz * a2[2]) < pl["hw"])
        best = np.where(ok & (t < best), t, best)
    best[~np.isfinite(best)] = np.nan
    return best


def char_mask(shot, h, w, pad=0.2):
    """Padded boxes around each character's projected bones (bp: [u, v, z])."""
    m = np.zeros((h, w), bool)
    for md in shot.get("models") or []:
        bp = np.array(md.get("bp") or [], np.float32)
        if not len(bp):
            continue
        u0, u1, v0, v1 = bp[:, 0].min(), bp[:, 0].max(), bp[:, 1].min(), bp[:, 1].max()
        p = pad * max(v1 - v0, 0.05)
        x0, x1 = int((u0 - p + 1) / 2 * w), int((u1 + p + 1) / 2 * w) + 1
        y0, y1 = int((1 - (v1 + p)) / 2 * h), int((1 - (v0 - p)) / 2 * h) + 1
        m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    return m


def check(inv, shot):
    """-> (bad_frac, n_checked, rel_err map) over plate pixels outside the characters. inv: inverse depth."""
    h, w = inv.shape
    z = analytic_depth(shot["studio"], h, w)
    inv = np.asarray(inv, np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(inv > 0, 1.0 / inv, np.nan)
        err = np.abs(d / z - 1)
    sel = np.isfinite(z) & ~char_mask(shot, h, w)
    # characters reach past their bone boxes (hands, hair, bulky or cut-off bodies): a pixel nearer than the
    # plate is still a character when its depth lies in a character's bone depth range (+- margin)
    near_ok = np.zeros((h, w), bool)
    for md in shot.get("models") or []:
        bp = np.array(md.get("bp") or [], np.float32)
        if len(bp) and bp.shape[1] >= 3:
            mg = 25.0 * float(md.get("scale") or 1) + 0.15 * float(bp[:, 2].max() - bp[:, 2].min())
            near_ok |= (d >= bp[:, 2].min() - mg) & (d <= bp[:, 2].max() + mg)
    sel &= ~(near_ok & (d < z * (1 - TOL)))
    n = int(sel.sum())
    bad = sel & ~(err < TOL)  # nan depth on a plate counts as bad
    return (float(bad.sum()) / n if n else None), n, err
