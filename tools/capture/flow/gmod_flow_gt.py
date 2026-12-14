# SPDX-License-Identifier: MIT-0
"""Ground-truth optical flow from Garry's Mod clip sessions (gmod_drive.py --mode clip).

    ~/.cache/refrakt/capture-venv/bin/python gmod_flow_gt.py --rec ~/.cache/refrakt/train-gmod/rec \
        [--out ~/.cache/refrakt/datasets/gmod-flow] [--split split_plan.json | --test-maps a,b] \
        [--stride 5] [--delete-raw] [--force]
    ~/.cache/refrakt/capture-venv/bin/python gmod_flow_gt.py --selftest   (geometry tests, no game needed)
    ~/.cache/refrakt/capture-venv/bin/python gmod_flow_gt.py --check-depth SESSION  (depth decode vs Lua probes)

Real engine data only: the flow is the reprojection of the recorded depth through the camera poses
the Lua script logged for those exact frames (static world; moving characters are masked out).

Frame sync: every clip frame carries a barcode (top-left, 21 cells of 6x6 px: 1 0 | FrameNumber %
65536, 16 bits MSB first | even parity | 0 1) drawn by Lua in PostRender/DrawOverlay; it is decoded
from the recorded colour and matched to lua_poses.jsonl (full FrameNumber, wrap resolved through the
recorder's present counter). A frame whose barcode cannot be read gets FrameNumber = present + offset
only when the nearest decoded frames on both sides agree on the offset.

Pairs: recorded frames t-1, t of one clip with FrameNumbers differing by exactly 1 and clip frame
i >= 1 (camera on the path), every --stride-th. Flow convention: current -> previous, pixels,
prev_pos = p + flow(p).

Per pair (frame t = current) the camera is Source's (x forward, y left, z up; angles pitch/yaw/roll),
pinhole with horizontal fov = the logged hfov at the real aspect, pixel centres at index + 0.5.
Linear view depth from standard D3D z with the CalcView znear/zfar: 1/d = (1 - z)/znear + z/zfar.
Validity: finite depth, not sky / far clear, target inside the previous frame, depth-consistent with
the previous frame's depth at the target (relative --tol against the bilinear value or the nearest
pixel), not inside a moving character's projected AABB (dilated, current frame and target in the
previous frame), not on the barcode. occ.png = 255 where the point is hidden behind nearer geometry in
the previous frame (target inside the frame, reprojected depth > the previous depth there).

Outputs (OUT/): <id>.png (current), <id>_prev.png, <id>_flow.npy (float16 HxWx2), <id>_valid.png,
<id>_invdepth.npy (float32, current, 0 = sky), <id>_occ.png, meta.jsonl. Whole maps are held out:
split = test when the map is a test map (--split / --test-maps) or the session was a test-map session.
Self-validation per pair: mean |current - warp(previous, flow)| vs |current - previous| on valid pixels
(photo_err_gt / photo_err_zero); pairs where the GT does not beat zero motion are flagged suspect.
"""
import argparse
import fcntl
import glob
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.normpath(os.path.join(HERE, "..", "..", "..", "ml"))

BC_CELL, BC_N = 6, 21


# ---------------------------------------------------------------- camera geometry (unit tested)

def angle_vectors(p, y, r):
    """Source AngleVectors (degrees) -> forward, right, up (world, z up)."""
    sp, cp = math.sin(math.radians(p)), math.cos(math.radians(p))
    sy, cy = math.sin(math.radians(y)), math.cos(math.radians(y))
    sr, cr = math.sin(math.radians(r)), math.cos(math.radians(r))
    fwd = np.array([cp * cy, cp * sy, -sp])
    right = np.array([-sr * sp * cy + cr * sy, -sr * sp * sy - cr * cy, -sr * cp])
    up = np.array([cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp])
    return fwd, right, up


class Cam:
    def __init__(self, origin, angles, hfov, w, h):
        self.o = np.asarray(origin, np.float64)
        self.R = np.stack(angle_vectors(*angles))  # rows: forward, right, up
        self.w, self.h = int(w), int(h)
        self.f = (self.w / 2.0) / math.tan(math.radians(hfov) / 2.0)

    @staticmethod
    def from_pose(ps):
        return Cam(ps["origin"], ps["angles"], ps["hfov"], ps["w"], ps["h"])

    def unproject(self, depth):
        """view depth HxW -> world points HxWx3 (pixel centres)."""
        h, w = depth.shape
        xn = (np.arange(w) + 0.5 - w / 2.0) / self.f
        yn = -(np.arange(h) + 0.5 - h / 2.0) / self.f
        fw, rt, up = self.R
        d = depth[..., None].astype(np.float64)
        dirs = fw[None, None] + xn[None, :, None] * rt[None, None] + yn[:, None, None] * up[None, None]
        return self.o + d * dirs

    def project(self, P):
        """world points ...x3 -> (x, y) pixel index coords, view depth z."""
        q = (P - self.o) @ self.R.T
        z = q[..., 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            x = self.w / 2.0 + self.f * q[..., 1] / z - 0.5
            y = self.h / 2.0 - self.f * q[..., 2] / z - 0.5
        return x, y, z


def lin_depth(z, near, far):
    """standard (not reversed) D3D [0,1] z -> view depth; inf at/after the far clear."""
    z = z.astype(np.float64)
    inv = (1.0 - z) / near + z / far
    with np.errstate(divide="ignore"):
        d = np.where((z < 1.0) & (inv > 0), 1.0 / inv, np.inf)
    return d


def z_from_depth(d, near, far):
    return ((1.0 / near - 1.0 / d) / (1.0 / near - 1.0 / far)).astype(np.float32)


def bilinear(img, x, y):
    """img HxW or HxWxC sampled at float coords (clamped); -> same leading shape as x."""
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)
    x0 = np.clip(np.floor(x).astype(np.int64), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, h - 2)
    fx, fy = x - x0, y - y0
    if img.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    a, b = img[y0, x0], img[y0, x0 + 1]
    c, d = img[y0 + 1, x0], img[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def box_rect(cam, mn, mx):
    """AABB -> (x0, y0, x1, y1) screen rect of its 8 corners; None if fully behind; 'all' if it
    straddles the camera plane (the camera is inside or right next to it)."""
    c = np.array([[mn[0] if i & 1 else mx[0], mn[1] if i & 2 else mx[1], mn[2] if i & 4 else mx[2]] for i in range(8)])
    x, y, z = cam.project(c)
    if (z <= 1).all():
        return None
    if (z <= 1).any():
        return "all"
    return float(x.min()), float(y.min()), float(x.max()), float(y.max())


def box_far(cam, mn, mx):
    """largest view depth of an AABB's corners (camera units)."""
    c = np.array([[mn[0] if i & 1 else mx[0], mn[1] if i & 2 else mx[1], mn[2] if i & 4 else mx[2]] for i in range(8)])
    return float(cam.project(c)[2].max())


def rect_mask(rects, x, y, dil):
    """pixels (x, y coords, any shape) inside any of the rects dilated by dil px."""
    m = np.zeros(np.shape(x), bool)
    for r in rects:
        if r == "all":
            m[:] = True
            continue
        m |= (x >= r[0] - dil) & (x <= r[2] + dil) & (y >= r[1] - dil) & (y <= r[3] + dil)
    return m


def flow_gt(depth_cur, depth_prev, cam_cur, cam_prev, tol=0.015):
    """-> flow HxWx2 (float64), consistent (in frame + depth agrees), occluded, in_frame, target x, y."""
    h, w = depth_cur.shape
    fin = np.isfinite(depth_cur)
    P = cam_cur.unproject(np.where(fin, depth_cur, 1.0))
    xp, yp, zp = cam_prev.project(P)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    flow = np.stack([xp - gx, yp - gy], -1)
    flow[~fin] = 0
    inside = fin & (zp > 1e-3) & (xp > -0.5) & (xp < w - 0.5) & (yp > -0.5) & (yp < h - 0.5)  # pixel area
    xs, ys = np.where(inside, xp, 0), np.where(inside, yp, 0)
    x0 = np.clip(np.floor(xs).astype(np.int64), 0, w - 2)
    y0 = np.clip(np.floor(ys).astype(np.int64), 0, h - 2)
    nb = np.stack([depth_prev[y0, x0], depth_prev[y0, x0 + 1], depth_prev[y0 + 1, x0], depth_prev[y0 + 1, x0 + 1]], 0)
    nbf = np.isfinite(nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.where(nbf, np.abs(zp[None] / nb - 1.0), np.inf)
        bl = bilinear(np.where(np.isfinite(depth_prev), depth_prev, 0.0), xs, ys)
        rel_bl = np.where(nbf.all(0), np.abs(zp / bl - 1.0), np.inf)
        # the nearest previous pixel must hold the same surface (bilinear is exact inside surfaces,
        # the nearest pixel keeps surfaces up to their own edges; a point that lands on the far side of
        # a depth edge by more than half a pixel counts as hidden)
        near_i = (np.rint(ys).astype(np.int64) > y0).astype(np.int64) * 2 + (np.rint(xs).astype(np.int64) > x0)
        rel_nn = np.take_along_axis(rel, near_i[None], 0)[0]
        consistent = inside & ((rel_nn < tol) | (rel_bl < tol))
        nbmax = np.where(nbf, nb, -np.inf).max(0)
        occluded = inside & ~consistent & nbf.all(0) & (zp > nbmax * (1 + tol))
    return flow, consistent, occluded, inside, xp, yp


# ---------------------------------------------------------------- barcode (Lua: drawBarcode)

def barcode_bits(v):
    bits = [1, 0] + [(v >> j) & 1 for j in range(15, -1, -1)]
    return bits + [sum(bits[2:]) & 1, 0, 1]


def decode_barcode(rgb_top, bx=2, by=2, cell=BC_CELL):
    """rgb_top: the top rows of the frame (HxWx3 uint8 or float 0..1). -> FrameNumber % 65536 or None."""
    a = rgb_top.astype(np.float32)
    if a.max() <= 1.0:
        a = a * 255
    vals = []
    for j in range(BC_N):
        x = bx + j * cell + cell // 2 - 1
        y = by + cell // 2 - 1
        vals.append(float(a[y:y + 2, x:x + 2].mean()))
    v = np.array(vals)
    if not ((v > 200) | (v < 55)).all():
        return None
    bits = (v > 127).astype(int).tolist()
    if bits[:2] != [1, 0] or bits[-2:] != [0, 1] or (sum(bits[2:18]) & 1) != bits[18]:
        return None
    n = 0
    for b in bits[2:18]:
        n = (n << 1) | b
    return n


# ---------------------------------------------------------------- recorder io

def _vk():
    if ML not in sys.path:
        sys.path.insert(0, ML)
    from refrakt_ml import vkformats
    return vkformats


def read_top(path, w, h, fmt, rows=16):
    """first rows of a raw colour dump -> RGB uint8 (8-bit formats only, else None)."""
    vk = _vk()
    if fmt not in (vk.B8G8R8A8_UNORM, vk.B8G8R8A8_SRGB, vk.R8G8B8A8_UNORM, vk.R8G8B8A8_SRGB):
        return None
    a = np.fromfile(path, dtype=np.uint8, count=w * rows * 4).reshape(rows, w, 4)
    return a[..., [2, 1, 0]] if fmt in (vk.B8G8R8A8_UNORM, vk.B8G8R8A8_SRGB) else a[..., :3]


def load_rgb8(sess, c):
    vk = _vk()
    rgb, kind = vk.decode_color(os.path.join(sess, c["file"]), c["w"], c["h"], c["format"])
    return vk.to_srgb8(rgb, kind, 0)[0]


def load_z(sess, d):
    return _vk().decode_depth(os.path.join(sess, d["file"]), d["w"], d["h"], d["format"])


def jsonl(p):
    if not os.path.isfile(p):
        return []
    out = []
    for l in open(p):
        l = l.strip()
        if l:
            try:
                out.append(json.loads(l))
            except ValueError:
                pass  # a truncated last line of a killed game
    return out


def sync_frames(sess, frames, poses, log):
    """recorder frames -> {FrameNumber: frame record}; barcode first, present-offset fallback."""
    lows = {}
    for fn in poses:
        lows.setdefault(fn & 0xFFFF, []).append(fn)
    dec = []  # (index, code)
    for i, fr in enumerate(frames):
        c = fr["color"]
        top = None
        try:
            top = read_top(os.path.join(sess, c["file"]), c["w"], c["h"], c["format"])
        except (OSError, ValueError):
            pass
        if top is None:
            try:
                top = load_rgb8(sess, c)[:16]
            except (OSError, ValueError):
                top = None
        dec.append((i, decode_barcode(top) if top is not None else None))
    pres = [fr.get("present", fr.get("frame")) for fr in frames]
    fnum = [None] * len(frames)
    offs = []
    for i, code in dec:  # unambiguous decodes first
        if code is not None and len(lows.get(code, [])) == 1:
            fnum[i] = lows[code][0]
            offs.append(fnum[i] - pres[i])
    off0 = int(np.median(offs)) if offs else 0
    for i, code in dec:
        if code is not None and fnum[i] is None and lows.get(code):
            fnum[i] = min(lows[code], key=lambda f: abs(f - pres[i] - off0))
    known = [i for i in range(len(frames)) if fnum[i] is not None]
    fb = 0
    for i in range(len(frames)):
        if fnum[i] is not None:
            continue
        lft = max((j for j in known if j < i), default=None)
        rgt = min((j for j in known if j > i), default=None)
        if lft is None or rgt is None:
            continue
        ol, orr = fnum[lft] - pres[lft], fnum[rgt] - pres[rgt]
        if ol == orr and (pres[i] + ol) in poses:
            fnum[i] = pres[i] + ol
            fb += 1
    out, dup = {}, 0
    for i, fn in enumerate(fnum):
        if fn is None:
            continue
        if fn in out:
            dup += 1
            continue
        out[fn] = frames[i]
    n_dec = sum(c is not None for _, c in dec)
    log(f"  sync: {len(frames)} captures, barcode {n_dec}, present-offset fallback {fb}, "
        f"unmatched {len(frames) - len(out) - dup}, duplicate FrameNumber {dup}")
    return out


# ---------------------------------------------------------------- one pair

def build_pair(sess, fr_c, fr_p, ps_c, ps_p, a):
    zc, zp = load_z(sess, fr_c["depth"]), load_z(sess, fr_p["depth"])
    near, far = float(ps_c["znear"]), float(ps_c["zfar"])
    dc, dp = lin_depth(zc, near, far), lin_depth(zp, near, far)
    dc[dc > a.far_frac * far] = np.inf
    dp[dp > a.far_frac * far] = np.inf
    h, w = dc.shape
    cc, cp = Cam.from_pose(ps_c), Cam.from_pose(ps_p)
    if (cc.w, cc.h) != (w, h):  # depth stretched to another size than the screen: rescale focal
        cc.f *= w / cc.w
        cp.f *= w / cp.w
        cc.w, cc.h, cp.w, cp.h = w, h, w, h
    flow, cons, occ, inside, xp, yp = flow_gt(dc, dp, cc, cp, a.tol)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    rc = [box_rect(cc, ch["aabb"][0], ch["aabb"][1]) for ch in ps_c.get("chars", []) if ch.get("moving")]
    rp = [box_rect(cp, ch["aabb"][0], ch["aabb"][1]) for ch in ps_p.get("chars", []) if ch.get("moving")]
    rc, rp = [r for r in rc if r], [r for r in rp if r]
    if getattr(a, "char_depth", 0) > 0:
        # --char-depth M: inside a moving character's screen box only where the current view depth is
        # at most M x the box's far corner depth (background behind a close character stays valid)
        chs = [ch for ch in ps_c.get("chars", []) if ch.get("moving")]
        moving = np.zeros(dc.shape, bool)
        for ch in chs:
            for cam, x, y in ((cc, gx, gy), (cp, xp, yp)):
                r = box_rect(cam, ch["aabb"][0], ch["aabb"][1])
                if not r:
                    continue
                zf = box_far(cam, ch["aabb"][0], ch["aabb"][1]) * a.char_depth
                moving |= rect_mask([r], x, y, a.dilate) & ~(dc > zf)
    else:
        moving = rect_mask(rc, gx, gy, a.dilate) | rect_mask(rp, xp, yp, a.dilate)
    bx, by, bw, bh = ps_c.get("barcode", [2, 2, BC_N * BC_CELL, BC_CELL])
    bm = [(bx, by, bx + bw - 1, by + bh - 1)]
    bar = rect_mask(bm, gx, gy, 4) | rect_mask(bm, xp, yp, 4)
    valid = cons & ~moving & ~bar
    occ = occ & ~moving & ~bar
    img_c = load_rgb8(sess, fr_c["color"])
    img_p = load_rgb8(sess, fr_p["color"])
    if img_c.shape[:2] != (h, w) or img_p.shape[:2] != (h, w):
        return None, "colour/depth size mismatch"
    fc, fp = img_c.astype(np.float32), img_p.astype(np.float32)
    warp = bilinear(fp, np.clip(xp, 0, w - 1), np.clip(yp, 0, h - 1))
    nv = int(valid.sum())
    if nv == 0:
        return None, "no valid pixels"
    e_gt = float(np.abs(fc - warp)[valid].mean())
    e_zero = float(np.abs(fc - fp)[valid].mean())
    mag = np.hypot(flow[..., 0], flow[..., 1])[valid]
    inv = np.where(np.isfinite(dc), 1.0 / dc, 0.0).astype(np.float32)
    stats = {"valid_frac": round(nv / valid.size, 4), "occ_frac": round(float(occ.mean()), 4),
             "moving_mask_frac": round(float(moving.mean()), 4), "sky_frac": round(float((~np.isfinite(dc)).mean()), 4),
             "mean_flow": round(float(mag.mean()), 3), "p99_flow": round(float(np.percentile(mag, 99)), 3),
             "max_flow": round(float(mag.max()), 3), "photo_err_gt": round(e_gt, 3), "photo_err_zero": round(e_zero, 3)}
    stats["suspect"] = bool(stats["mean_flow"] > 0.5 and e_gt > 0.5 * e_zero)
    return {"img_c": img_c, "img_p": img_p, "flow": flow, "valid": valid, "occ": occ, "inv": inv}, stats


# ---------------------------------------------------------------- sessions

def test_maps_of(a):
    tm = {m for m in a.test_maps.split(",") if m}
    if a.split and os.path.isfile(a.split):
        tm |= set(json.load(open(a.split)).get("test_maps", []))
    return tm


def process_session(sess, a, test_maps, meta_f, log):
    from PIL import Image
    g = json.load(open(os.path.join(sess, "gmod_session.json")))
    poses = {p["frame"]: p for p in jsonl(os.path.join(sess, "lua_poses.jsonl"))}
    clips = {c["k"]: c for c in jsonl(os.path.join(sess, "lua_clips.jsonl"))}
    frames = [f for f in jsonl(os.path.join(sess, "frames.jsonl"))
              if os.path.exists(os.path.join(sess, f["depth"]["file"])) and os.path.exists(os.path.join(sess, f["color"]["file"]))]
    log(f"{os.path.basename(sess)} ({g['map']}): {len(frames)} raw captures, {len(poses)} pose lines, {len(clips)} clips")
    if not frames or not poses:
        return 0, []
    byfn = sync_frames(sess, frames, poses, log)
    split = "test" if (g["map"] in test_maps or g.get("split") == "test") else "train"
    n, errs, built = 0, [], []
    for fn in sorted(byfn):
        ps_c, ps_p = poses.get(fn), poses.get(fn - 1)
        if not ps_c or not ps_p or (fn - 1) not in byfn or ps_c["clip"] != ps_p["clip"]:
            continue
        i = ps_c["i"]
        cl = clips.get(ps_c["clip"], {})
        # spread at most --max-per-clip pairs over the clip (output size: ~25 MB per pair)
        st_eff = max(a.stride, -(-int(cl.get("N", 100)) // max(1, a.max_per_clip))) if a.max_per_clip else a.stride
        if i < 1 or i > cl.get("N", 10 ** 9) or i % st_eff:
            continue
        res, st = build_pair(sess, byfn[fn], byfn[fn - 1], ps_c, ps_p, a)
        if res is None:
            log(f"  f{fn}: skipped ({st})")
            continue
        if st["valid_frac"] < a.min_valid:
            continue
        sid = f"{g['map']}-{os.path.basename(sess)[-6:]}-c{ps_c['clip']:03d}-f{fn:07d}"
        o = os.path.join(a.out, sid)
        Image.fromarray(res["img_c"]).save(o + ".png", compress_level=6)
        Image.fromarray(res["img_p"]).save(o + "_prev.png", compress_level=6)
        np.save(o + "_flow.npy", np.nan_to_num(res["flow"]).astype(np.float16))
        Image.fromarray(res["valid"].astype(np.uint8) * 255).save(o + "_valid.png")
        Image.fromarray(res["occ"].astype(np.uint8) * 255).save(o + "_occ.png")
        np.save(o + "_invdepth.npy", res["inv"])
        rec = {"id": sid, "game": "gmod", "map": g["map"], "session": os.path.basename(sess), "round": g.get("round", 0),
               "clip": ps_c["clip"], "i": i, "frame": fn, "frame_prev": fn - 1,
               "src_frame": byfn[fn]["frame"], "src_frame_prev": byfn[fn - 1]["frame"],
               "w": res["inv"].shape[1], "h": res["inv"].shape[0], "path": cl.get("path"), "animated": cl.get("animated"),
               "fov": ps_c["fov"], "hfov": ps_c["hfov"], "fov_prev": ps_p["fov"], "near": ps_c["znear"], "far": ps_c["zfar"],
               "test_models": any(m.get("split") == "test" for m in cl.get("models", [])),
               "split": split, "flow": "current->previous, px, prev_pos = p + flow(p)"}
        rec.update(st)
        meta_f.write(json.dumps(rec) + "\n")
        meta_f.flush()
        errs.append((st["photo_err_gt"], st["photo_err_zero"], st["mean_flow"], st["suspect"]))
        built.append((st["mean_flow"], fn))
        n += 1
    if built and a.sync_check:
        sync_check(sess, byfn, poses, sorted(built)[-a.sync_check:], a, log)
    return n, errs


def sync_check(sess, byfn, poses, built, a, log):
    """Barcode/pose sync sanity: photometric GT error of the fastest pairs with the poses shifted by
    -2..2 frames; the true offset (0) must win clearly. Smooth paths make +-1 close, so it is a ratio."""
    res = {}
    for dlt in (-2, -1, 0, 1, 2):
        es = []
        for _, fn in built:
            pc, pp = poses.get(fn + dlt), poses.get(fn - 1 + dlt)
            if not pc or not pp:
                continue
            r, st = build_pair(sess, byfn[fn], byfn[fn - 1], pc, pp, a)
            if r is not None:
                es.append(st["photo_err_gt"])
        if es:
            res[dlt] = float(np.mean(es))
    if res:
        best = min(res, key=res.get)
        log("  sync check (photo err by pose offset): " + ", ".join(f"{k:+d}: {v:.2f}" for k, v in sorted(res.items())) +
            ("" if best == 0 else f"  WARNING: best offset {best:+d}, frame sync is off"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rec", default=os.path.expanduser("~/.cache/refrakt/train-gmod/rec"))
    ap.add_argument("--session", action="append", default=[], help="only these session dirs")
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/refrakt/datasets/gmod-flow"))
    ap.add_argument("--split", help="split json with test_maps (plan_and_run --split-out)")
    ap.add_argument("--test-maps", default="")
    ap.add_argument("--stride", type=int, default=5, help="every n-th clip frame as a pair")
    ap.add_argument("--max-per-clip", type=int, default=10, help="at most this many pairs per clip, evenly spread (0 = all)")
    ap.add_argument("--tol", type=float, default=0.015, help="relative depth tolerance of the consistency test")
    ap.add_argument("--dilate", type=float, default=12, help="px around moving characters' boxes")
    ap.add_argument("--char-depth", type=float, default=0,
                    help="mask moving characters' boxes only up to this factor x the box's far depth (0 = whole box)")
    ap.add_argument("--far-frac", type=float, default=0.9, help="depth beyond this share of zfar = sky")
    ap.add_argument("--min-valid", type=float, default=0.2)
    ap.add_argument("--sync-check", type=int, default=4, help="pairs per session for the pose-offset check (0 = off)")
    ap.add_argument("--delete-raw", action="store_true", help="delete the session's raw dumps once built")
    ap.add_argument("--force", action="store_true", help="rebuild sessions marked done")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-depth", metavar="SESSION", help="decode a shots session's depth against its Lua probes")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.check_depth:
        return check_depth(a.check_depth)
    os.makedirs(a.out, exist_ok=True)
    lock = open(os.path.join(a.out, ".build.lock"), "a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    test_maps = test_maps_of(a)
    sessions = a.session or sorted(os.path.dirname(p) for p in glob.glob(os.path.join(a.rec, "*", "gmod_session.json")))
    meta_f = open(os.path.join(a.out, "meta.jsonl"), "a")
    tot, all_errs = 0, []
    for s in sessions:
        s = os.path.abspath(s)
        gp = os.path.join(s, "gmod_session.json")
        if not os.path.isfile(gp) or json.load(open(gp)).get("mode") != "clip":
            continue
        mark = os.path.join(s, ".flow_gt_done")
        if os.path.exists(mark) and not a.force:
            continue
        t0 = time.time()
        n, errs = process_session(s, a, test_maps, meta_f, print)
        tot += n
        all_errs += errs
        if errs:
            e = np.array([x[:3] for x in errs])
            print(f"  {n} pairs in {time.time() - t0:.0f} s: photo err gt {e[:, 0].mean():.2f} vs zero {e[:, 1].mean():.2f} "
                  f"(8-bit levels), mean |flow| {e[:, 2].mean():.2f} px, suspect {sum(x[3] for x in errs)}", flush=True)
        json.dump({"pairs": n, "stride": a.stride, "t": time.time()}, open(mark, "w"))
        if a.delete_raw and n:
            for fr in jsonl(os.path.join(s, "frames.jsonl")):
                for k in ("color", "depth", "scene"):
                    if k in fr:
                        try:
                            os.remove(os.path.join(s, fr[k]["file"]))
                        except OSError:
                            pass
    meta_f.close()
    if all_errs:
        e = np.array([x[:3] for x in all_errs])
        print(f"total {tot} pairs: photo err gt {e[:, 0].mean():.2f} vs zero {e[:, 1].mean():.2f}, "
              f"suspect {sum(x[3] for x in all_errs)}")
    else:
        print(f"total {tot} pairs")
    return 0


# ---------------------------------------------------------------- checks

def check_depth(sess):
    """shots session: view depth at the Lua probe pixels vs the probes' traced view-space z."""
    shots = {s["k"]: s for s in jsonl(os.path.join(sess, "lua_shots.jsonl"))}
    frames = {f["frame"]: f for f in jsonl(os.path.join(sess, "frames.jsonl"))}
    errs = []
    for p in jsonl(os.path.join(sess, "shot_frames.jsonl")):
        s, fr = shots.get(p["k"]), frames.get(p["frame"])
        if not s or not fr or not os.path.exists(os.path.join(sess, fr["depth"]["file"])):
            continue
        d = lin_depth(load_z(sess, fr["depth"]), s["znear"], s["zfar"])
        h, w = d.shape
        for pr in s["probes"]:
            if not pr["hit"] or pr["sky"] or not pr["world"] or pr["z"] <= 0:
                continue
            x = (pr["u"] + 1) / 2 * w - 0.5
            y = (1 - pr["v"]) / 2 * h - 0.5
            v = bilinear(d, np.array([x]), np.array([y]))[0]
            errs.append(abs(v / pr["z"] - 1))
    e = np.array(errs)
    if not e.size:
        print("no probes with raw depth on disk")
        return 1
    print(f"{len(e)} probes: median rel err {np.median(e):.5f}, within 1% {np.mean(e < 0.01):.1%}, within 5% {np.mean(e < 0.05):.1%}")
    return 0


def _raycast(o, dirs, planes):
    """synthetic scene: nearest t > 0.5 with o + t dirs on one of the axis-aligned plane rects."""
    best = np.full(dirs.shape[:-1], np.inf)
    for n, c, lo, hi in planes:
        n = np.asarray(n, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (c - o @ n) / (dirs @ n)
        P = o + t[..., None] * dirs
        ok = (t > 1e-3) & np.all((P >= np.asarray(lo) - 1e-6) & (P <= np.asarray(hi) + 1e-6), -1)
        best = np.where(ok & (t < best), t, best)
    return best


def _raycast_planes(cam, planes, h, w):
    """view depth image of the synthetic scene (dirs scaled so that t = view depth)."""
    xn = (np.arange(w) + 0.5 - w / 2.0) / cam.f
    yn = -(np.arange(h) + 0.5 - h / 2.0) / cam.f
    fw, rt, up = cam.R
    return _raycast(cam.o, fw + xn[None, :, None] * rt + yn[:, None, None] * up, planes)


def _texture(P):
    return (np.sin(P[..., 0] * 0.03) * np.cos(P[..., 1] * 0.025) + np.sin(P[..., 2] * 0.035 + P[..., 0] * 0.01)) * 60 + 128


def selftest():
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'} {name} {info}")

    f, r, u = angle_vectors(0, 0, 0)
    check("axes at 0,0,0: fwd +x, right -y, up +z", np.allclose(f, [1, 0, 0]) and np.allclose(r, [0, -1, 0]) and np.allclose(u, [0, 0, 1]))
    f, r, u = angle_vectors(30, 70, 20)
    check("axes orthonormal", np.allclose(np.stack([f, r, u]) @ np.stack([f, r, u]).T, np.eye(3)))
    check("yaw 90 looks +y (left)", np.allclose(angle_vectors(0, 90, 0)[0], [0, 1, 0]))
    check("pitch +30 looks down", angle_vectors(30, 0, 0)[0][2] < 0)

    h, w = 108, 192
    rng = np.random.default_rng(1)
    cam = Cam([10, -20, 64], [12, 33, 5], 90.0, w, h)
    d = rng.uniform(20, 3000, (h, w))
    x, y, z = cam.project(cam.unproject(d))
    gx, gy = np.meshgrid(np.arange(w), np.arange(h))
    check("unproject/project round trip", np.abs(x - gx).max() < 1e-6 and np.abs(y - gy).max() < 1e-6 and np.abs(z / d - 1).max() < 1e-9,
          f"max err {max(np.abs(x - gx).max(), np.abs(y - gy).max()):.2e} px")
    fl, cons, occ, ins, _, _ = flow_gt(d, d, cam, cam)
    check("identity pose -> zero flow, all consistent", np.abs(fl).max() < 1e-6 and cons.all())

    W, H, hf = 1920, 1080, 90.0
    dl = 2.0
    cc, cp = Cam([0, 0, 0], [0, dl, 0], hf, W, H), Cam([0, 0, 0], [0, 0, 0], hf, W, H)
    dd = rng.uniform(50, 5000, (H, W))
    fl, *_ = flow_gt(dd, dd, cc, cp)
    F = (W / 2) / math.tan(math.radians(hf / 2))
    xs = np.arange(W) + 0.5 - W / 2
    want = (W / 2 + F * np.tan(np.arctan(xs / F) - math.radians(dl)) - 0.5) - np.arange(W)
    check("yaw +2 deg (turn left): centre row shift = analytic", np.abs(fl[H // 2 - 1, :, 0] - want).max() < 1e-6 and
          abs(fl[H // 2, W // 2, 0] + F * math.tan(math.radians(dl))) < 0.01,
          f"centre flow_x {fl[H // 2, W // 2, 0]:.3f} px (-f tan 2deg = {-F * math.tan(math.radians(dl)):.3f})")
    check("pure rotation flow is depth independent", np.abs(fl - flow_gt(dd * 3, dd * 3, cc, cp)[0]).max() < 1e-6)

    zr = np.geomspace(3, 30000, 2000)
    zz = z_from_depth(zr, 2.0, 40000.0)
    dz = lin_depth(zz, 2.0, 40000.0)
    check("raw z (float32) -> linear depth", np.abs(dz / zr - 1).max() < 2e-3, f"max rel err {np.abs(dz / zr - 1).max():.1e}")

    # synthetic scene: floor + wall + a box in front; general motion (translation, pitch, roll, zoom)
    planes = [([0, 0, 1], 0.0, [-2000, -2000, 0], [2000, 2000, 0]),
              ([1, 0, 0], 900.0, [900, -2000, 0], [900, 2000, 800]),
              ([1, 0, 0], 300.0, [300, -60, 0], [300, 60, 150]),
              ([0, 1, 0], 60.0, [240, 60, 0], [300, 60, 150])]
    h2, w2 = 270, 480
    cp = Cam([0, -40, 90], [8, 3, 0], 80.0, w2, h2)
    cc = Cam([14, -22, 95], [9.5, 6, 3], 76.0, w2, h2)
    dc_ = _raycast_planes(cc, planes, h2, w2)
    dp_ = _raycast_planes(cp, planes, h2, w2)
    imc = _texture(cc.unproject(np.where(np.isfinite(dc_), dc_, 1)))
    imp = _texture(cp.unproject(np.where(np.isfinite(dp_), dp_, 1)))
    fl, cons, occ, ins, xp, yp = flow_gt(dc_, dp_, cc, cp)
    warp = bilinear(imp, np.clip(xp, 0, w2 - 1), np.clip(yp, 0, h2 - 1))
    v = cons
    e_gt, e_zero = np.abs(imc - warp)[v].mean(), np.abs(imc - imp)[v].mean()
    check("synthetic scene: warp(prev, GT) matches current", e_gt < 0.03 * e_zero,
          f"photo err gt {e_gt:.3f} vs zero {e_zero:.3f}, valid {v.mean():.1%}, mean |flow| {np.hypot(*fl[v].T).mean():.1f} px")
    # exact visibility in the previous frame: cast the ray from the prev camera to the point
    P = cc.unproject(np.where(np.isfinite(dc_), dc_, 1))
    tv = _raycast(cp.o, P - cp.o, planes)  # t = 1 at the point itself
    hidden = ins & (tv < 0.98)
    visible = ins & (tv > 0.999)
    ring = hidden & ~occ  # hidden but not flagged: must be the 1-px rim next to the occluder
    check("synthetic scene: occlusion mask = exact ray visibility", occ.sum() > 50 and (occ & visible).sum() == 0
          and (occ & hidden).sum() >= 0.85 * hidden.sum() and not (ring & cons).sum() > 0.2 * hidden.sum(),
          f"occ {occ.sum()} px, truly hidden {hidden.sum()} px, flagged-but-visible {(occ & visible).sum()}, "
          f"hidden-but-valid {(ring & cons).sum()}")

    # moving-box mask
    cam = Cam([0, 0, 0], [0, 0, 0], 90.0, 192, 108)
    rr = box_rect(cam, [100, -10, -10], [120, 10, 10])
    F = 96.0
    check("box projection", rr and abs(rr[0] - (96 - 10 * F / 100 - 0.5)) < 1e-6 and abs(rr[2] - (96 + 10 * F / 100 - 0.5)) < 1e-6, str(rr))
    check("box straddling the camera masks all", box_rect(cam, [-5, -5, -5], [50, 5, 5]) == "all")

    # barcode round trip + wrap disambiguation
    good = True
    for v in (0, 1, 12345, 65535, 40000):
        img = np.full((16, 140, 3), 90, np.uint8)
        for j, b in enumerate(barcode_bits(v)):
            img[2:2 + BC_CELL, 2 + j * BC_CELL:2 + (j + 1) * BC_CELL] = 255 * b
        good &= decode_barcode(img) == v
    bad = np.full((16, 140, 3), 90, np.uint8)
    check("barcode round trip, garbage rejected", good and decode_barcode(bad) is None)
    print("selftest", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
