# SPDX-License-Identifier: MIT-0
"""Adaptive-rate AI depth (`[depth] rate_hz`): sequences + scoring.

  rate_eval.py make OUT_ROOT [--frames 240]
      Writes high-frame-rate sequences with exact ground truth, built from one still
      frame with real engine depth (tools/motion-eval dataset layout, one directory each):
        pan-<src>     camera pan: a 1280x720 window slides over the 1080p frame at
                      2.0 / 0.4 px per frame (480 px/s at 240 fps); no parallax
        strafe-<src>  camera strafe: every pixel moves left by (0.5 + 2.0 x near) px per
                      frame (near = normalised inverse depth), forward-splatted with a
                      depth test, so near objects slide over the background and reveal
                      it (disocclusion); revealed pixels get inpainted colour and no
                      ground truth (_valid = 0)
      Per frame: seq-NNNNNN.png, _invdepth.npy (real inverse depth), _valid.png,
      _flow.npy (f32 HxWx2, current -> previous px, the engine motion).

  rate_eval.py score SEQ_DIR RUN_DIR [--json out.json]
      RUN_DIR = refrakt-motion-eval --depth output (<id>_depth.npy, <id>_dunc.npy,
      refrakt.log). Prints, in % of the 0..1 depth range:
        wobble   mean |d_t - warp(d_t-1)| with the true motion, on pixels whose true
                 depth did not change (flicker, as tools/depth-flicker/flicker.py)
        error    mean |aligned prediction - real depth| (per-frame least-squares
                 affine fit, real depth normalised to its 2..98 % range)
        error_p90  90th percentile of the per-frame error (worst frames, e.g. the
                 warped ones right before a new result)
        unc      mean depth.2 uncertainty; unc@rev on pixels revealed within the last
                 8 frames (strafe)
      plus inferences/s and refraktd ms/s from the provider's log.
"""
import argparse
import glob
import json
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as pl  # noqa: E402

DATA = os.path.expanduser("~/.cache/refrakt/datasets")
SOURCES = {"badlands": "tf2/tf_linux64-cp_badlands-000229", "downtown": "cp2077/cp2077-citycenter-downtown-00-000711"}
W, H = 1280, 720


def load(src):
    ds, fid = src.split("/", 1)
    c = cv2.imread(os.path.join(DATA, ds, fid + ".png"), cv2.IMREAD_COLOR)
    d = np.load(os.path.join(DATA, ds, fid + "_invdepth.npy")).astype(np.float32)
    vp = os.path.join(DATA, ds, fid + "_valid.png")
    v = cv2.imread(vp, cv2.IMREAD_GRAYSCALE) > 127 if os.path.exists(vp) else np.ones(d.shape, bool)
    if c.shape[:2] != (1080, 1920):
        c = cv2.resize(c, (1920, 1080), interpolation=cv2.INTER_AREA)
    if d.shape != (1080, 1920):
        d = cv2.resize(d, (1920, 1080), interpolation=cv2.INTER_NEAREST)
        v = cv2.resize(v.astype(np.uint8), (1920, 1080), interpolation=cv2.INTER_NEAREST) > 0
    v &= np.isfinite(d) & (d > 0)
    d = np.where(v, d, 0).astype(np.float32)
    return c, d, v


def write(out, t, col, inv, valid, flow):
    base = os.path.join(out, f"seq-{t:06d}")
    cv2.imwrite(base + ".png", col)
    np.save(base + "_invdepth.npy", inv.astype(np.float32))
    cv2.imwrite(base + "_valid.png", (valid * 255).astype(np.uint8))
    np.save(base + "_flow.npy", flow.astype(np.float32))


def make_pan(c, d, v, out, n):
    vx, vy = 2.0, 0.4
    for t in range(n):
        ox, oy = 40 + vx * t, 40 + vy * t
        M = np.float32([[1, 0, -ox], [0, 1, -oy]])
        col = cv2.warpAffine(c, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        inv = cv2.warpAffine(d, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        val = cv2.warpAffine(v.astype(np.uint8), np.float32([[1, 0, -round(ox)], [0, 1, -round(oy)]]), (W, H),
                             flags=cv2.INTER_NEAREST) > 0
        flow = np.broadcast_to(np.float32([vx, vy]), (H, W, 2))
        write(out, t, col, inv, val, flow)


def make_strafe(c, d, v, out, n):
    a, b = 0.5, 2.0
    lo, hi = np.percentile(d[v], [2, 98])
    near = np.clip((d - lo) / max(hi - lo, 1e-9), 0, 1)
    speed = (a + b * near).astype(np.float32)  # px per frame, leftwards
    order = np.argsort(near.ravel(), kind="stable")  # far first, nearer pixels overwrite
    ys, xs = np.divmod(order, 1920)
    wx, wy = 60, 180
    bg_speed = a + b * cv2.erode(near, np.ones((31, 31), np.uint8))  # background near a revealed hole
    for t in range(n):
        xd = xs - speed.ravel()[order] * t
        canvas_c = np.zeros((1080, 1920, 3), np.uint8)
        canvas_d = np.zeros((1080, 1920), np.float32)
        canvas_v = np.zeros((1080, 1920), bool)
        canvas_s = np.full((1080, 1920), np.nan, np.float32)
        hit = np.zeros((1080, 1920), bool)
        for dx in (0, 1):  # two-pixel footprint closes the cracks of stretched surfaces
            xi = np.floor(xd).astype(np.int64) + dx
            ok = (xi >= 0) & (xi < 1920)
            yy, xx, oo = ys[ok], xi[ok], order[ok]
            canvas_c[yy, xx] = c.reshape(-1, 3)[oo]
            canvas_d[yy, xx] = d.ravel()[oo]
            canvas_v[yy, xx] = v.ravel()[oo]
            canvas_s[yy, xx] = speed.ravel()[oo]
            hit[yy, xx] = True
        win = (slice(wy, wy + H), slice(wx, wx + W))
        col, inv, val, sp, h = canvas_c[win], canvas_d[win], canvas_v[win], canvas_s[win], hit[win]
        hole = (~h).astype(np.uint8)
        col = cv2.inpaint(col, hole, 3, cv2.INPAINT_TELEA) if hole.any() else col
        sp = np.where(h, sp, bg_speed[win])
        flow = np.zeros((H, W, 2), np.float32)
        flow[..., 0] = sp  # current -> previous: the point was further right one frame ago
        write(out, t, col, inv, val & h, flow)


def cmd_make(a):
    for name, src in SOURCES.items():
        c, d, v = load(src)
        for kind, fn in (("pan", make_pan), ("strafe", make_strafe)):
            out = os.path.join(a.out, f"{kind}-{name}")
            os.makedirs(out, exist_ok=True)
            fn(c, d, v, out, a.frames)
            print("wrote", out, flush=True)


def norm(g, valid):
    lo, hi = np.percentile(g[valid], [2, 98])
    return np.clip((g - lo) / max(hi - lo, 1e-9), 0, 1)


def parse_log(path):
    span = req = ms = 0.0
    results = []
    for line in open(path, errors="replace"):
        m = re.search(r"depth: rate .* over ([\d.]+) s: [\d.]+ fps, ([\d.]+) inferences/s .*refraktd ([\d.]+) ms/s", line)
        if m:
            s = float(m.group(1))
            span += s
            req += float(m.group(2)) * s
            ms += float(m.group(3)) * s
        m = re.search(r"refraktd ms min [\d.]+ p50 ([\d.]+)", line)
        if m:
            results.append(float(m.group(1)))
    return dict(inf_per_s=req / span if span else float("nan"), refraktd_ms_per_s=ms / span if span else float("nan"),
                infer_ms=float(np.median(results)) if results else float("nan"))


def cmd_score(a):
    ids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(a.seq, "seq-??????.png")))
    wob, err, unc, uncrev, per = [], [], [], [], []
    prev = None
    revealed_age = None
    for t, fid in enumerate(ids):
        dp = os.path.join(a.run, fid + "_depth.npy")
        if not os.path.exists(dp):
            prev = None
            continue
        d = np.load(dp).astype(np.float32)
        g = np.load(os.path.join(a.seq, fid + "_invdepth.npy"))
        valid = cv2.imread(os.path.join(a.seq, fid + "_valid.png"), cv2.IMREAD_GRAYSCALE) > 127
        flow = np.load(os.path.join(a.seq, fid + "_flow.npy"))
        u = np.load(os.path.join(a.run, fid + "_dunc.npy")).astype(np.float32) if os.path.exists(
            os.path.join(a.run, fid + "_dunc.npy")) else None
        gn = norm(g, valid)
        x, y = d[valid], gn[valid]
        A = np.stack([x, np.ones_like(x)], 1)
        ab = np.linalg.lstsq(A, y, rcond=None)[0]
        e = float(np.mean(np.abs(A @ ab - y)))
        # revealed this frame: no valid source in the previous frame's ground truth
        if prev is not None:
            pd, inside = pl.warp(prev["d"], flow)
            pg, _ = pl.warp(prev["g"], flow)
            pv, _ = pl.warp(prev["valid"].astype(np.float32), flow)
            stable = inside & valid & (pv > 0.99) & (np.abs(pg - g) < 0.02 * np.abs(g) + 1e-9)
            stable[:4], stable[-4:], stable[:, :4], stable[:, -4:] = False, False, False, False
            if stable.sum() > 1000:
                wob.append(float(np.mean(np.abs(d[stable] - pd[stable]))))
            rev = inside & valid & ~stable
            age, _ = pl.warp(revealed_age, flow, border=0)
            revealed_age = np.where(rev & (pv < 0.5), 0, np.nan_to_num(age, nan=99) + 1)
        else:
            revealed_age = np.full(d.shape, 99, np.float32)
        if u is not None:
            unc.append(float(u[valid].mean()))
            m = (revealed_age < 8)
            if m.sum() > 200:
                uncrev.append(float(u[m].mean()))
        per.append(dict(t=t, err=e))
        err.append(e)
        prev = dict(d=d, g=g, valid=valid)
    pct = lambda v: 100 * float(np.mean(v)) if v else float("nan")  # noqa: E731
    res = dict(wobble=pct(wob), error=pct(err), unc=pct(unc), unc_revealed=pct(uncrev), frames=len(err))
    # worst-case lag: the 10 % worst frames
    if err:
        res["error_p90"] = 100 * float(np.percentile(err, 90))
    log = os.path.join(a.run, "refrakt.log")
    if os.path.exists(log):
        res.update(parse_log(log))
    print(json.dumps(res))
    if a.json:
        json.dump(dict(res, per_frame=per), open(a.json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make")
    m.add_argument("out")
    m.add_argument("--frames", type=int, default=240)
    s = sp.add_parser("score")
    s.add_argument("seq")
    s.add_argument("run")
    s.add_argument("--json")
    a = ap.parse_args()
    cmd_make(a) if a.cmd == "make" else cmd_score(a)


if __name__ == "__main__":
    main()
