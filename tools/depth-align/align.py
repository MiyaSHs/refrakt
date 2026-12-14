# SPDX-License-Identifier: MIT-0
"""Depth/colour alignment probe: how far the depth effects sample sits from the picture.

    python align.py [--sheet OUT.png] [--json OUT.json] [--ref-depth] INPUT...
    python align.py --selftest

INPUT is one of
  * a REFRAKT_DUMP dump dir (source.png + depth.npy, optional prev.png; processed.png from the
    `debug_depth_align` effect in mode 1 = the depth as the effects sample it, R channel);
  * a recorder session dir (REFRAKT_RECORD: frames.jsonl, fNNNNNN.color.raw / .depth.raw) or one
    of its frames (`SESSION:fNNNNNN`);
  * a pair `COLOR.png,DEPTH.npy` (any inverse depth, H x W [x C]).

Measures, on depth edges (Sobel of inverse depth, relative to its level) vs colour edges (Sobel
of luma):
  shift      edge-map cross-correlation over +-8 px (sub-pixel peak), per tile (4 x 3), mean
             (dx, dy) in px; + = the depth is to the right / below the colour.
  scale      linear fit of the tile shifts against tile position: dx = a + sx * (x - W/2) and
             likewise y. sx, sy != 0 is a scale / resolution mismatch (render scale, a depth image
             of another size stretched wrongly); a constant a with sx ~ 0 is a translation
             (half texel, viewport offset).
  outward    per depth-edge pixel: walk along the inverse-depth gradient (towards the near side)
             and find the strongest colour edge within +-8 px; the signed distance (px) of that
             colour edge from the depth edge. > 0: the depth silhouette lies OUTSIDE the object
             (foreground depth fattened / dilated onto the background, effects "above" the
             object); < 0 inside. Median and mean over pixels with a clear colour peak.
  lag        (dumps with prev.png) shift of the depth against the previous colour frame vs the
             current one, and the camera shift between the two colour frames.
--ref-depth: for recorder sessions with real depth, use the colour edges anyway (default). With
`--against DUMP_OR_NPY` the reference edges come from another depth map (e.g. engine depth)
instead of colour: depth vs depth, no texture edges.
"""
import argparse
import json
import os
import sys

import numpy as np

R = 8


def load_png(p):
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0


def luma(c):
    return c[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def sobel(a):
    p = np.pad(a, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    return gx / 8.0, gy / 8.0


def depth_edges(inv):
    gx, gy = sobel(inv)
    lvl = np.maximum(inv, 0.02)
    return np.hypot(gx, gy) / lvl, gx, gy


def color_edges(col):
    gx, gy = sobel(luma(col))
    return np.hypot(gx, gy)


def resize_to(a, w, h):
    if a.shape[1] == w and a.shape[0] == h:
        return a
    import cv2
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------- inputs

def from_dump(d, use_processed=False):
    col = load_png(os.path.join(d, "source.png"))
    h, w = col.shape[:2]
    inv = None
    if use_processed and os.path.exists(os.path.join(d, "processed.png")):
        inv = load_png(os.path.join(d, "processed.png"))[..., 0]  # debug_depth_align mode 1
    if inv is None:
        inv = np.load(os.path.join(d, "depth.npy")).astype(np.float32)
        inv = inv[..., 0] if inv.ndim == 3 else inv
    prev = load_png(os.path.join(d, "prev.png")) if os.path.exists(os.path.join(d, "prev.png")) else None
    info = {}
    if os.path.exists(os.path.join(d, "info.json")):
        info = json.load(open(os.path.join(d, "info.json")))
    native = inv.shape[::-1]
    return dict(name=os.path.basename(d.rstrip("/")), color=col, inv=resize_to(inv, w, h), prev=prev,
                depth_native=native, info=info)


def _rec_color(path, w, h, fmt):
    raw = np.fromfile(path, dtype=np.uint8)
    if fmt == 97:
        return np.clip(raw.view(np.float16).reshape(h, w, 4).astype(np.float32)[..., :3], 0, 1)
    if fmt == 64:
        v = raw.view(np.uint32).reshape(h, w)
        return np.stack([(v >> s) & 1023 for s in (0, 10, 20)], -1).astype(np.float32) / 1023.0
    img = raw.reshape(h, w, 4)[..., :3].astype(np.float32) / 255.0
    return img[..., ::-1] if fmt in (44, 50) else img


MAX_FRAMES = 12


def from_record(session, frame=None):
    frames = [json.loads(l) for l in open(os.path.join(session, "frames.jsonl")) if l.strip()]
    if not frame and len(frames) > MAX_FRAMES:  # evenly spread subset
        frames = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, MAX_FRAMES)]
    sess = json.load(open(os.path.join(session, "session.json"))) if os.path.exists(
        os.path.join(session, "session.json")) else {}
    out = []
    for fr in frames:
        c, dd = fr["color"], fr["depth"]
        stem = c["file"].split(".")[0]
        if frame and stem != frame:
            continue
        cw, ch, cfmt = c["w"], c["h"], c["format"]
        dw, dh = dd["w"], dd["h"]
        cp, dp = os.path.join(session, c["file"]), os.path.join(session, dd["file"])
        if not (os.path.exists(cp) and os.path.exists(dp)):
            continue
        col = _rec_color(cp, cw, ch, cfmt)
        z = np.fromfile(dp, dtype=np.float32).reshape(dh, dw)
        rev = fr.get("layer_reversed_z", float(np.median(z)) < 0.5)
        inv = z if rev else 1.0 - z
        hi = np.percentile(inv, 99)
        inv = np.clip(inv / max(hi, 1e-6), 0, 1)
        out.append(dict(name=os.path.basename(session.rstrip("/")) + ":" + stem, color=col,
                        inv=resize_to(inv.astype(np.float32), cw, ch), prev=None, depth_native=(dw, dh), info=dict(fr, render=(dd.get("render_w"), dd.get("render_h")))))
    return out


def load_inputs(arg, use_processed):
    if "," in arg:
        c, d = arg.split(",", 1)
        col = load_png(c)
        inv = np.load(d).astype(np.float32)
        inv = inv[..., 0] if inv.ndim == 3 else inv
        return [dict(name=os.path.basename(c), color=col, inv=resize_to(inv, col.shape[1], col.shape[0]),
                     prev=None, depth_native=inv.shape[::-1], info={})]
    if ":" in arg and os.path.isdir(arg.split(":")[0]):
        s, f = arg.split(":", 1)
        return from_record(s, f)
    if os.path.exists(os.path.join(arg, "frames.jsonl")):
        return from_record(arg)
    if os.path.exists(os.path.join(arg, "source.png")):
        return [from_dump(arg, use_processed)]
    subs = sorted(x for x in os.listdir(arg) if os.path.exists(os.path.join(arg, x, "source.png")))
    return [from_dump(os.path.join(arg, x), use_processed) for x in subs]


# ---------------------------------------------------------------- measures

def ncc_shift(ref, mov, r=None):
    """Best (dx, dy) such that mov(p + d) ~ ref(p), sub-pixel; and the peak score."""
    r = R if r is None else r
    h, w = ref.shape
    c = ref[r:h - r, r:w - r]
    c = c - c.mean()
    nc = np.linalg.norm(c) + 1e-9
    sc = np.full((2 * r + 1, 2 * r + 1), -2.0)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            m = mov[r + dy:h - r + dy, r + dx:w - r + dx]
            m = m - m.mean()
            sc[dy + r, dx + r] = float((c * m).sum() / (nc * (np.linalg.norm(m) + 1e-9)))
    iy, ix = np.unravel_index(np.argmax(sc), sc.shape)

    def sub(a, b, cc):
        den = a - 2 * cc + b
        return 0.0 if abs(den) < 1e-12 else float(np.clip(0.5 * (a - b) / den, -0.5, 0.5))
    fx = sub(sc[iy, ix - 1], sc[iy, ix + 1], sc[iy, ix]) if 0 < ix < 2 * r else 0.0
    fy = sub(sc[iy - 1, ix], sc[iy + 1, ix], sc[iy, ix]) if 0 < iy < 2 * r else 0.0
    return ix - r + fx, iy - r + fy, float(sc[iy, ix]), float(sc[r, r])


def _soft(e, q=99.0):
    hi = np.percentile(e, q)
    return np.clip(e / max(hi, 1e-9), 0, 1)


def tiles_shift(ce, de, nx=4, ny=3, min_energy=0.002):
    h, w = ce.shape
    rows = []
    for j in range(ny):
        for i in range(nx):
            y0, y1 = j * h // ny, (j + 1) * h // ny
            x0, x1 = i * w // nx, (i + 1) * w // nx
            a, b = ce[y0:y1, x0:x1], de[y0:y1, x0:x1]
            if b.mean() < min_energy or a.mean() < min_energy:
                continue
            dx, dy, pk, s0 = ncc_shift(a, b)
            if pk < 0.05:
                continue
            rows.append(dict(cx=(x0 + x1) / 2 - w / 2, cy=(y0 + y1) / 2 - h / 2, dx=dx, dy=dy, peak=pk,
                             w=float(b.mean())))
    return rows


def fit_scale(rows, key, pos):
    if len(rows) < 3:
        return None, None
    x = np.array([r[pos] for r in rows])
    y = np.array([r[key] for r in rows])
    if np.ptp(x) < 1:
        return float(y.mean()), 0.0
    A = np.stack([np.ones_like(x), x], 1)
    (a, s), *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(a), float(s)


def bilinear(img, x, y):
    h, w = img.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy
            + img[y0 + 1, x0 + 1] * fx * fy)


def outward(inv, ref_e, r=None, thr=0.08, max_pts=40000, seed=0):
    """Signed distance (px) from each depth edge to the strongest reference edge along the
    inverse-depth gradient (+ = towards the near side = the depth silhouette is outside)."""
    r = R if r is None else r
    de, gx, gy = depth_edges(inv)
    h, w = inv.shape
    # local maxima of the depth edge across the edge (thin the ridge) + strong enough
    m = de > thr
    m[:r + 1, :] = m[-r - 1:, :] = False
    m[:, :r + 1] = m[:, -r - 1:] = False
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return dict(n=0)
    g = np.hypot(gx[ys, xs], gy[ys, xs]) + 1e-12
    nx_, ny_ = gx[ys, xs] / g, gy[ys, xs] / g
    a = bilinear(de, xs + nx_, ys + ny_)
    b = bilinear(de, xs - nx_, ys - ny_)
    keep = (de[ys, xs] >= a) & (de[ys, xs] >= b)
    ys, xs, nx_, ny_ = ys[keep], xs[keep], nx_[keep], ny_[keep]
    if len(ys) > max_pts:
        sel = np.random.default_rng(seed).choice(len(ys), max_pts, replace=False)
        ys, xs, nx_, ny_ = ys[sel], xs[sel], nx_[sel], ny_[sel]
    steps = np.arange(-r, r + 0.01, 0.5)
    prof = np.stack([bilinear(ref_e, xs + s * nx_, ys + s * ny_) for s in steps], 1)
    k = np.argmax(prof, 1)
    pk = prof[np.arange(len(k)), k]
    base = np.median(prof, 1)
    clear = (pk > 0.15) & (pk > 2.0 * base + 1e-6) & (k > 0) & (k < len(steps) - 1)
    # sub-step parabola
    kk = np.clip(k, 1, len(steps) - 2)
    l, c, rr = prof[np.arange(len(k)), kk - 1], prof[np.arange(len(k)), kk], prof[np.arange(len(k)), kk + 1]
    den = l - 2 * c + rr
    off = np.where(np.abs(den) > 1e-9, 0.5 * (l - rr) / np.where(np.abs(den) > 1e-9, den, 1), 0)
    s = steps[kk] + 0.5 * np.clip(off, -1, 1)
    s = s[clear]
    if len(s) < 50:
        return dict(n=int(len(s)))
    return dict(n=int(len(s)), median=float(np.median(s)), mean=float(np.mean(s)),
                trimmed=float(np.mean(np.clip(s, np.percentile(s, 10), np.percentile(s, 90)))),
                share_out=float(np.mean(s > 0.75)), share_in=float(np.mean(s < -0.75)),
                hist=np.histogram(s, bins=np.arange(-R - 0.25, R + 0.5, 0.5))[0].tolist())


def scale_search(ref_e, de, lo=0.6, hi=1.4, step=0.005, ds=4):
    """Coarse global scale between depth and colour edges (quarter resolution): depth(p * s about an
    anchor) ~ colour(p). Anchors: top-left (render scale / viewport in a corner of a bigger target)
    and centre. Returns (s, anchor, score, score at s = 1)."""
    import cv2
    a = cv2.resize(ref_e, (ref_e.shape[1] // ds, ref_e.shape[0] // ds), interpolation=cv2.INTER_AREA)
    b = cv2.resize(de, (de.shape[1] // ds, de.shape[0] // ds), interpolation=cv2.INTER_AREA)
    a = cv2.GaussianBlur(a, (0, 0), 1.0)
    b = cv2.GaussianBlur(b, (0, 0), 1.0)
    a = a - cv2.GaussianBlur(a, (0, 0), 8.0)  # high-pass: edge-density trends give false peaks
    b = b - cv2.GaussianBlur(b, (0, 0), 8.0)
    h, w = a.shape
    av = a - a.mean()
    na = np.linalg.norm(av) + 1e-9
    best, s1 = (1.0, "tl", -2.0), -2.0
    for anchor in ("tl", "c"):
        cx, cy = (0.0, 0.0) if anchor == "tl" else (w / 2, h / 2)
        for sc in np.arange(lo, hi + 1e-9, step):
            M = np.float32([[sc, 0, cx - sc * cx], [0, sc, cy - sc * cy]])
            m = cv2.warpAffine(b, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT)
            m = m - m.mean()
            v = float((av * m).sum() / (na * (np.linalg.norm(m) + 1e-9)))
            if abs(sc - 1) < 1e-6:
                s1 = max(s1, v)
            if v > best[2]:
                best = (float(sc), anchor, v)
    return best[0], best[1], best[2], s1


def measure(item, against=None):
    col, inv = item["color"], item["inv"]
    ref_e = _soft(color_edges(col)) if against is None else _soft(depth_edges(against)[0])
    de = _soft(depth_edges(inv)[0])
    rows = tiles_shift(ref_e, de)
    out = dict(name=item["name"], size=[col.shape[1], col.shape[0]], depth_native=list(item["depth_native"]))
    if rows:
        wts = np.array([r["w"] * r["peak"] for r in rows])
        out["shift"] = dict(dx=float(np.average([r["dx"] for r in rows], weights=wts)),
                            dy=float(np.average([r["dy"] for r in rows], weights=wts)), tiles=len(rows))
        ax, sx = fit_scale(rows, "dx", "cx")
        ay, sy = fit_scale(rows, "dy", "cy")
        out["scale"] = dict(ax=ax, sx=sx, ay=ay, sy=sy)
        out["tiles"] = rows
    dx, dy, pk, s0 = ncc_shift(ref_e, de)
    out["global"] = dict(dx=dx, dy=dy, peak=pk, at0=s0)
    gs, ga, gsc, g1 = scale_search(ref_e, de)
    out["global_scale"] = dict(scale=gs, anchor=ga, score=gsc, score_at_1=g1)
    out["outward"] = outward(inv, ref_e)
    if item.get("prev") is not None and against is None:
        pe = _soft(color_edges(item["prev"]))
        ddx, ddy, ppk, _ = ncc_shift(pe, de)
        cdx, cdy, cpk, _ = ncc_shift(_soft(color_edges(item["prev"])), _soft(color_edges(col)))
        c2 = cdx * cdx + cdy * cdy
        sh = out.get("shift", dict(dx=dx, dy=dy))
        # depth = colour of k frames ago -> depth content displaced by -k x (camera shift per frame)
        k = -(sh["dx"] * cdx + sh["dy"] * cdy) / c2 if c2 > 0.25 else None
        out["lag"] = dict(depth_vs_prev=[ddx, ddy, ppk], depth_vs_cur=[dx, dy, pk], camera_shift=[cdx, cdy, cpk],
                          frames=k)
    return out


# ---------------------------------------------------------------- sheet

def sheet(items, results, path, crop=320):
    from PIL import Image, ImageDraw
    tiles = []
    for it, res in zip(items, results):
        col, inv = it["color"], it["inv"]
        de = depth_edges(inv)[0]
        ce = _soft(color_edges(col))
        thr = np.clip(np.percentile(de, 97), 0.01, 0.08)  # strongest ~3 % of depth edges
        ov = col.copy()
        ov[ce > 0.35] = ov[ce > 0.35] * 0.4 + np.array([0, 0.9, 1.0]) * 0.6
        ov[de > thr] = [1, 0, 1]
        h, w = inv.shape
        # crop around the strongest depth-edge cluster
        k = np.ones(64) / 64
        rowsum = np.convolve((de > thr).sum(1), k, "same")
        colsum = np.convolve((de > thr).sum(0), k, "same")
        cy, cx = int(np.argmax(rowsum)), int(np.argmax(colsum))
        y0, x0 = np.clip(cy - crop // 2, 0, max(0, h - crop)), np.clip(cx - crop // 2, 0, max(0, w - crop))
        cr = ov[y0:y0 + crop, x0:x0 + crop]
        cr = np.kron(cr, np.ones((2, 2, 1)))
        full = ov[::max(1, w // 640), ::max(1, w // 640)]
        lo, hi = np.percentile(inv, 2), np.percentile(inv, 98)
        dv = np.clip((inv - lo) / max(hi - lo, 1e-6), 0, 1)
        dep = np.repeat(dv[::max(1, w // 640), ::max(1, w // 640), None], 3, 2)
        hh = max(full.shape[0], cr.shape[0])
        canvas = np.ones((hh + 40, full.shape[1] * 2 + cr.shape[1] + 20, 3)) * 0.1
        canvas[40:40 + full.shape[0], :full.shape[1]] = full
        canvas[40:40 + dep.shape[0], full.shape[1] + 10:full.shape[1] * 2 + 10] = dep
        canvas[40:40 + cr.shape[0], full.shape[1] * 2 + 20:] = cr
        im = Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        s = res.get("shift", {})
        o = res.get("outward", {})
        sc = res.get("scale", {})
        txt = "%s  shift dx %+.2f dy %+.2f px  scale sx %s sy %s  outward median %s mean %s (n %d)" % (
            res["name"], s.get("dx", float("nan")), s.get("dy", float("nan")),
            "%+.4f" % sc["sx"] if sc.get("sx") is not None else "-", "%+.4f" % sc["sy"] if sc.get("sy") is not None else "-",
            "%+.2f" % o["median"] if "median" in o else "-", "%+.2f" % o["mean"] if "mean" in o else "-", o.get("n", 0))
        if "global_scale" in res:
            txt += "  gscale %.3f@%s" % (res["global_scale"]["scale"], res["global_scale"]["anchor"])
        if "lag" in res:
            L = res["lag"]
            txt += "  | cam %+.1f,%+.1f  depth-vs-prev peak %.2f vs cur %.2f" % (
                L["camera_shift"][0], L["camera_shift"][1], L["depth_vs_prev"][2], L["depth_vs_cur"][2])
        d.text((6, 4), txt, fill=(255, 255, 255))
        d.text((6, 20), "magenta = depth edges (as sampled)  cyan = colour edges   | depth | 2x crop", fill=(200, 200, 200))
        tiles.append(im)
    W = max(t.width for t in tiles)
    H = sum(t.height for t in tiles)
    out = Image.new("RGB", (W, H), (20, 20, 20))
    y = 0
    for t in tiles:
        out.paste(t, (0, y))
        y += t.height
    out.save(path)


# ---------------------------------------------------------------- self test

def selftest():
    rng = np.random.default_rng(1)
    h, w = 360, 640
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    inv = np.full((h, w), 0.2, np.float32)
    col = np.stack([np.full((h, w), 0.3)] * 3, -1).astype(np.float32)
    col += rng.normal(0, 0.01, col.shape).astype(np.float32)
    shapes = [(120, 100, 60), (400, 220, 70), (520, 90, 40), (250, 280, 50), (300, 130, 35), (90, 280, 45)]
    for cx, cy, r in shapes:
        m = (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
        inv[m] = 0.8
        col[m] = [0.8, 0.5, 0.2]
    ok = True

    def check(name, cond, got):
        nonlocal ok
        print("%-34s %s  %s" % (name, "ok" if cond else "FAIL", got))
        ok &= bool(cond)
    r0 = measure(dict(name="ref", color=col, inv=inv, prev=None, depth_native=(w, h)))
    check("aligned: shift ~0", abs(r0["shift"]["dx"]) < 0.3 and abs(r0["shift"]["dy"]) < 0.3, r0["shift"])
    check("aligned: outward ~0", abs(r0["outward"]["median"]) < 0.6, r0["outward"]["median"])
    sh = np.roll(np.roll(inv, 3, 1), -2, 0)
    r1 = measure(dict(name="shift", color=col, inv=sh, prev=None, depth_native=(w, h)))
    check("shifted (+3,-2): shift", abs(r1["shift"]["dx"] - 3) < 0.4 and abs(r1["shift"]["dy"] + 2) < 0.4, r1["shift"])
    from scipy.ndimage import grey_dilation
    disk = (np.mgrid[-2:3, -2:3] ** 2).sum(0) <= 4
    dl = grey_dilation(inv, footprint=disk)
    r2 = measure(dict(name="dilate", color=col, inv=dl, prev=None, depth_native=(w, h)))
    check("dilated 2 px: outward ~+2", 1.4 < r2["outward"]["median"] < 2.6, r2["outward"]["median"])
    check("dilated 2 px: shift ~0", abs(r2["shift"]["dx"]) < 0.8 and abs(r2["shift"]["dy"]) < 0.8, r2["shift"])
    import cv2
    s = 1.02  # depth rendered at 102 % and stretched about the centre
    M = np.float32([[s, 0, (1 - s) * w / 2], [0, s, (1 - s) * h / 2]])
    sc = cv2.warpAffine(inv, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    r3 = measure(dict(name="scale", color=col, inv=sc, prev=None, depth_native=(w, h)))
    check("scaled 1.02: sx ~ +0.02", abs(r3["scale"]["sx"] - 0.02) < 0.006, r3["scale"])
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*")
    ap.add_argument("--sheet")
    ap.add_argument("--json")
    ap.add_argument("--processed", action="store_true", help="dumps: depth from processed.png R (probe mode 1)")
    ap.add_argument("--against", help="reference depth (.npy or dump dir) instead of colour edges")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--radius", type=int, default=8, help="search window (px) for the shift / outward measures")
    ap.add_argument("--max", type=int, default=12, help="recorder sessions: frames per session (evenly spread)")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    global MAX_FRAMES, R
    MAX_FRAMES = a.max
    R = a.radius
    items = []
    for x in a.inputs:
        items += load_inputs(x, a.processed)
    ref = None
    if a.against:
        if os.path.isdir(a.against):
            ref = np.load(os.path.join(a.against, "depth.npy")).astype(np.float32)
        else:
            ref = np.load(a.against).astype(np.float32)
        ref = ref[..., 0] if ref.ndim == 3 else ref
    results = []
    for it in items:
        r = measure(it, None if ref is None else resize_to(ref, it["inv"].shape[1], it["inv"].shape[0]))
        results.append(r)
        s, o, sc = r.get("shift", {}), r["outward"], r.get("scale", {})
        print("%-40s shift %+.2f %+.2f  scale sx %s sy %s  outward med %s mean %s n %d%s%s" % (
            r["name"][:40], s.get("dx", float("nan")), s.get("dy", float("nan")),
            "%+.4f" % sc["sx"] if sc.get("sx") is not None else "-",
            "%+.4f" % sc["sy"] if sc.get("sy") is not None else "-",
            "%+.2f" % o["median"] if "median" in o else "-", "%+.2f" % o["mean"] if "mean" in o else "-", o.get("n", 0),
            "  gscale %.3f@%s (%.2f vs %.2f at 1)" % (r["global_scale"]["scale"], r["global_scale"]["anchor"],
                                                     r["global_scale"]["score"], r["global_scale"]["score_at_1"]),
            ("  cam %+.1f %+.1f, depth~prev %.3f depth~cur %.3f lag %s fr" % (
                r["lag"]["camera_shift"][0], r["lag"]["camera_shift"][1], r["lag"]["depth_vs_prev"][2],
                r["lag"]["depth_vs_cur"][2],
                "%.2f" % r["lag"]["frames"] if r["lag"]["frames"] is not None else "-")) if "lag" in r else ""))
    if results:
        def agg(f):
            v = [f(r) for r in results]
            v = [x for x in v if x is not None]
            return (float(np.mean(v)), float(np.median(v)), len(v)) if v else None
        summary = dict(
            dx=agg(lambda r: r.get("shift", {}).get("dx")), dy=agg(lambda r: r.get("shift", {}).get("dy")),
            sx=agg(lambda r: r.get("scale", {}).get("sx")), sy=agg(lambda r: r.get("scale", {}).get("sy")),
            outward_median=agg(lambda r: r["outward"].get("median")),
            global_scale=agg(lambda r: r["global_scale"]["scale"]),
            lag_frames=agg(lambda r: r.get("lag", {}).get("frames")))
        print("SUMMARY (mean, median, n):", json.dumps(summary))
        if a.json:
            json.dump(dict(summary=summary, frames=results), open(a.json, "w"), indent=1)
    if a.sheet and items:
        sheet(items[:8], results[:8], a.sheet)


if __name__ == "__main__":
    main()
