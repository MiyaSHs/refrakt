# SPDX-License-Identifier: MIT-0
"""Offline engine-reproject motion (the injector's `engine_motion.comp`, same maths in numpy) for a GT dataset.

    ~/.cache/refrakt/ml-venv/bin/python tools/motion-eval/engine_reproject.py --dataset DS --rec REC_ROOT \
        --out PRED [--fallback PRED_COMPUTE] [--tol 0.02]

For every pair of DS/meta.jsonl (gmod_flow_gt.py layout: session, src_frame, src_frame_prev = recorder frames) it reads the recorder's raw
depth (fNNNNNN.depth.raw, f32) of both frames and the engine camera the layer logged for them
(frames.jsonl "viewproj", REFRAKT_CAMERA), and writes PRED/<id>_mv.npy (f16 HxWx2, px, current -> previous) and
<id>_conf.npy (1 = camera motion, 0 = dynamic / no fallback), the layout metrics.py scores. Pixels whose
predicted previous depth disagrees with the previous depth by more than --tol (relative) are dynamic: they take
the --fallback prediction (the optical flow backend's output for the same ids) when given, as the layer does.
Pairs without a camera on both frames are skipped and counted.
"""
import argparse
import json
import os
import sys

import numpy as np


def reproj_constants(vp_cur, vp_prev):
    """cam_logic.cpp makeReproj: M = VP_prev * inv(VP_cur), rCur / qPrev = row 3 of the inverses."""
    ic = np.linalg.inv(vp_cur)
    ip = np.linalg.inv(vp_prev)
    return vp_prev @ ic, ic[3], ip[3]


def engine_flow(z, zprev, vp_cur, vp_prev, tol):
    """engine_motion.comp on full-res raw z (output extent = depth extent). Returns flow HxWx2, dynamic HxW."""
    h, w = z.shape
    M, r, q = reproj_constants(vp_cur, vp_prev)
    ys, xs = np.mgrid[0:h, 0:w]
    u = (xs + 0.5) / w
    v = (ys + 0.5) / h
    n = np.stack([2 * u - 1, 1 - 2 * v, z.astype(np.float64), np.ones_like(u)], -1)
    c = n @ M.T
    s = n @ r
    bad = ~(c[..., 3] * s > 0) | (np.abs(c[..., 3]) < 1e-20)
    cw = np.where(bad, 1.0, c[..., 3])
    qx, qy = c[..., 0] / cw, c[..., 1] / cw
    pu, pv = qx * 0.5 + 0.5, 0.5 - 0.5 * qy
    flow = np.stack([(pu - u) * w, (pv - v) * h], -1)
    pred = cw / np.where(bad, 1.0, s)
    inside = (pu >= 0) & (pu <= 1) & (pv >= 0) & (pv <= 1)
    bx = np.floor(pu * w - 0.5).astype(np.int64)
    by = np.floor(pv * h - 0.5).astype(np.int64)
    best = np.full(z.shape, np.inf)
    for j in (0, 1):
        for i in (0, 1):
            tx = np.clip(bx + i, 0, w - 1)
            ty = np.clip(by + j, 0, h - 1)
            zp = zprev[ty, tx].astype(np.float64)
            tu, tv = (tx + 0.5) / w, (ty + 0.5) / h
            m = np.stack([2 * tu - 1, 1 - 2 * tv, zp, np.ones_like(tu)], -1)
            d = 1.0 / (m @ q)
            best = np.minimum(best, np.abs(d - pred) / np.maximum(np.abs(d), 1e-6))
    dyn = bad | (inside & (best > tol))
    flow[bad] = 0
    return flow, dyn


def warp_err(cur, prev, flow):
    """per-pixel mean |cur - prev(p + flow)| (bilinear, 8-bit units) and the inside mask."""
    from scipy import ndimage
    h, w = cur.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    X, Y = xs + flow[..., 0], ys + flow[..., 1]
    wp = np.stack([ndimage.map_coordinates(prev[..., c], [Y, X], order=1, mode="nearest") for c in range(3)], -1)
    inside = (X >= 0) & (X <= w - 1) & (Y >= 0) & (Y <= h - 1)
    return np.abs(cur - wp).mean(-1), inside


def pair_stats(ds, pid, flow, dyn, fb_dir):
    from PIL import Image
    cur = np.asarray(Image.open(os.path.join(ds, pid + ".png")).convert("RGB"), np.float64)
    prev = np.asarray(Image.open(os.path.join(ds, pid + "_prev.png")).convert("RGB"), np.float64)
    if not os.path.exists(os.path.join(ds, pid + "_flow.npy")):  # no GT (rec_pairs.py): warp error, all pixels
        r = {"dyn": float(dyn.mean()), "n": dyn.size, "ndyn": int(dyn.sum())}
        preds = {"engine+fallback": flow, "zero": np.zeros_like(flow)}
        if fb_dir and os.path.exists(os.path.join(fb_dir, pid + "_mv.npy")):
            preds["optical flow alone"] = np.load(os.path.join(fb_dir, pid + "_mv.npy")).astype(np.float64)
        for k, f in preds.items():
            e, inside = warp_err(cur, prev, f)
            r["all_" + k] = e[inside]
            r["warp_" + k] = e[dyn & inside]
        return r
    gt = np.load(os.path.join(ds, pid + "_flow.npy")).astype(np.float64)
    valid = np.asarray(Image.open(os.path.join(ds, pid + "_valid.png"))) > 127
    r = {"epe_static": np.linalg.norm(flow - gt, axis=-1)[valid & ~dyn], "gt_mag": np.linalg.norm(gt, axis=-1)[valid],
         "dyn": float(dyn.mean()), "n": dyn.size, "ndyn": int(dyn.sum()), "valid_dyn": int((valid & dyn).sum())}
    if dyn.any():
        preds = {"engine+fallback": flow, "zero": np.zeros_like(flow)}
        if fb_dir and os.path.exists(os.path.join(fb_dir, pid + "_mv.npy")):
            preds["optical flow alone"] = np.load(os.path.join(fb_dir, pid + "_mv.npy")).astype(np.float64)
        for k, f in preds.items():
            e, inside = warp_err(cur, prev, f)
            r["warp_" + k] = e[dyn & inside]
    return r


def print_stats(st):
    if "epe_static" not in st[0]:
        for k in ("engine+fallback", "optical flow alone", "zero"):
            v = [s["all_" + k] for s in st if "all_" + k in s]
            if v:
                v = np.concatenate(v)
                print(f"warp error, all pixels, {k}: {v.mean():.2f} (8-bit levels, {len(st)} pairs)", file=sys.stderr)
        st = [dict(s, epe_static=np.zeros(0), gt_mag=np.zeros(1), valid_dyn=0) for s in st]
    epe = np.concatenate([s["epe_static"] for s in st])
    mag = np.concatenate([s["gt_mag"] for s in st])
    ndyn = sum(s["ndyn"] for s in st)
    n = sum(s["n"] for s in st)
    if epe.size:
        print(f"static (GT-valid, engine-confident) pixels: {epe.size}, EPE {epe.mean():.4f} px, p99 "
              f"{np.percentile(epe, 99):.4f}, >0.5 px {100 * (epe > 0.5).mean():.3f} %; GT |flow| mean {mag.mean():.1f} "
              f"p95 {np.percentile(mag, 95):.1f} max {mag.max():.1f} px; GT-valid pixels marked dynamic "
              f"{sum(s['valid_dyn'] for s in st)}", file=sys.stderr)
    print(f"dynamic (routed to optical flow): {100 * ndyn / n:.2f} % of pixels; per pair max "
          f"{100 * max(s['dyn'] for s in st):.2f} %", file=sys.stderr)
    for k in ("engine+fallback", "optical flow alone", "zero"):
        v = [s["warp_" + k] for s in st if "warp_" + k in s]
        if v:
            v = np.concatenate(v)
            print(f"  warp error on dynamic pixels, {k}: {v.mean():.2f} (8-bit levels, n {v.size})", file=sys.stderr)


def jsonl(p):
    out = []
    for line in open(p):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--rec", required=True, help="recorder root holding the sessions")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fallback", help="prediction dir of the optical flow backend (same ids)")
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--stats", action="store_true",
                    help="print static EPE vs GT and the dynamic pixels' share and photometric warp error")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    meta = jsonl(os.path.join(a.dataset, "meta.jsonl"))
    frames_cache = {}
    stats = []
    done = skipped = 0
    dyn_fracs = []
    for m in meta:
        sess = os.path.join(a.rec, m["session"])
        if sess not in frames_cache:
            fj = os.path.join(sess, "frames.jsonl")
            frames_cache[sess] = {f["frame"]: f for f in jsonl(fj)} if os.path.exists(fj) else {}
        fr = frames_cache[sess]
        fc, fp = fr.get(m["src_frame"]), fr.get(m["src_frame_prev"])  # recorder frame indices
        if not fc or not fp or "viewproj" not in fc or "viewproj" not in fp:
            skipped += 1
            continue
        w, h = fc["depth"]["w"], fc["depth"]["h"]

        def load(f):
            return np.fromfile(os.path.join(sess, f["depth"]["file"]), np.float32).reshape(h, w)

        vc = np.array(fc["viewproj"], np.float64).reshape(4, 4)
        vpp = np.array(fp["viewproj"], np.float64).reshape(4, 4)
        flow, dyn = engine_flow(load(fc), load(fp), vc, vpp, a.tol)
        conf = (~dyn).astype(np.float32)
        if a.fallback:
            fb = os.path.join(a.fallback, m["id"] + "_mv.npy")
            if os.path.exists(fb):
                f2 = np.load(fb).astype(np.float64)
                if f2.shape[:2] == flow.shape[:2]:
                    flow[dyn] = f2[dyn]
                    cf = os.path.join(a.fallback, m["id"] + "_conf.npy")
                    if os.path.exists(cf):
                        conf[dyn] = np.load(cf).astype(np.float32)[dyn]
        if a.stats:
            stats.append(pair_stats(a.dataset, m["id"], flow, dyn, a.fallback))
        np.save(os.path.join(a.out, m["id"] + "_mv.npy"), flow.astype(np.float16))
        np.save(os.path.join(a.out, m["id"] + "_conf.npy"), conf.astype(np.float16))
        dyn_fracs.append(float(dyn.mean()))
        done += 1
    if stats:
        print_stats(stats)
    print(f"engine_reproject: {done} pairs written, {skipped} skipped (no camera on both frames); "
          f"dynamic share mean {np.mean(dyn_fracs) if dyn_fracs else 0:.3f}", file=sys.stderr)
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
