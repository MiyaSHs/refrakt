# SPDX-License-Identifier: MIT-0
"""AO quality metrics (docs/screenspace.md "AO quality") on refrakt-ss-eval runs.

Layout (AO_QA_ROOT, default ~/.cache/refrakt/ao-quality):
  frames/<scene>/{real.npy,valid.png,...}        (ssgi_frames.py)
  runs/<tag>/<res>/<scene>/<v6|real>/ao/*.npy     AO-only view (debug = 1), the
                                                  last records of a static repeat
Metrics, AO in points (0..100 = 1 - visibility x 100):
  noise   RMS of the high-pass AO (AO - Gaussian sigma 2 px) on flat areas
          (planar real depth > 16 px from silhouettes): speckle
  stair   RMS of the AO derivative ALONG real-depth edges (tangent of the
          smoothed log-depth gradient, +-1 px), band <= 4 px around
          silhouettes: staircase / blocks along edges
  flicker mean |AO_k - AO_k-1| over the saved records of a static frame
          (rotating noise must not show as flicker)
  err     mean |AO - reference| (reference tag on the same depth; -)
  halo / crease / flat   darkening bands of ao_halo.py (halo must not regress)
  ms      refrakt-ss-eval GPU median of the effect's record()

usage: ao_quality.py [--ref TAG] [--res 1080] TAG [TAG ...]   -> table + json
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

Q = os.environ.get("AO_QA_ROOT", os.path.expanduser("~/.cache/refrakt/ao-quality"))
JUMP = 0.3


def load_runs(tag, res, sc, dep):
    fs = sorted(glob.glob(f"{Q}/runs/{tag}/{res}/{sc}/{dep}/ao/*.npy"))
    return [np.load(f).astype(np.float32) for f in fs]


_mask_cache = {}


def masks(sc, shape):
    key = (sc, shape)
    if key in _mask_cache:
        return _mask_cache[key]
    H, W = shape
    d = np.load(f"{Q}/frames/{sc}/real.npy").astype(np.float32)
    valid = cv2.imread(f"{Q}/frames/{sc}/valid.png", 0) > 127
    lg = np.log(np.maximum(d, 1e-4))
    if d.shape != shape:
        lg = cv2.resize(lg, (W, H), interpolation=cv2.INTER_LINEAR)
        valid = cv2.resize(valid.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        d = np.exp(lg)
    s = H / 1080.0  # bands in 1080p px
    valid &= d > 0.02
    fg_edge = np.zeros((H, W), bool)
    bg_edge = np.zeros((H, W), bool)
    for ax in (0, 1):
        dd = np.roll(lg, -1, axis=ax) - lg
        m = np.abs(dd) > JUMP
        if ax == 0:
            m[-1, :] = False
        else:
            m[:, -1] = False
        nb_near, me_near = m & (dd > 0), m & (dd < 0)
        bg_edge |= nb_near
        fg_edge |= me_near
        fg_edge |= np.roll(nb_near, 1, axis=ax)
        bg_edge |= np.roll(me_near, 1, axis=ax)
    dist_fg = cv2.distanceTransform((~fg_edge).astype(np.uint8), cv2.DIST_L2, 5)
    dist_bg = cv2.distanceTransform((~bg_edge).astype(np.uint8), cv2.DIST_L2, 5)
    is_bg = dist_bg < dist_fg
    near_any = np.minimum(dist_fg, dist_bg)
    halo = valid & is_bg & (dist_bg >= 2 * s) & (dist_bg <= 12 * s)
    sm = cv2.GaussianBlur(lg, (0, 0), 3 * s)
    lap = cv2.Laplacian(sm, cv2.CV_32F, ksize=5)
    far = valid & (near_any > 16 * s)
    crease = far & (lap < -np.percentile(-lap[far], 90)) if far.any() else far
    flat = far & ~crease
    # edge band + tangent for the staircase metric
    sm2 = cv2.GaussianBlur(lg, (0, 0), 2 * s)
    gx = cv2.Sobel(sm2, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm2, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.hypot(gx, gy) + 1e-9
    band = valid & (near_any <= 4 * s) & (near_any >= 1)
    tx, ty = -gy / gm, gx / gm
    r = dict(halo=halo, crease=crease, flat=flat, valid=valid, band=band, tx=tx, ty=ty)
    _mask_cache[key] = r
    return r


def stair(ao, m):
    H, W = ao.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    a = cv2.remap(ao, xx + m["tx"], yy + m["ty"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    b = cv2.remap(ao, xx - m["tx"], yy - m["ty"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    d = 0.5 * (a - b)
    return 100 * float(np.sqrt(np.mean(d[m["band"]] ** 2)))


def metrics(tag, res, sc, dep, ref=None):
    rs = load_runs(tag, res, sc, dep)
    if not rs:
        return None
    ao = rs[-1]
    m = masks(sc, ao.shape)
    s = ao.shape[0] / 1080.0
    D = 1.0 - ao
    hp = ao - cv2.GaussianBlur(ao, (0, 0), 2 * s)
    r = {
        "noise": 100 * float(np.sqrt(np.mean(hp[m["flat"]] ** 2))),
        "stair": stair(ao, m),
        "flicker": 100 * float(np.mean([np.abs(rs[k] - rs[k - 1])[m["valid"]].mean() for k in range(1, len(rs))]))
        if len(rs) > 1 else float("nan"),
        "halo": 100 * float(D[m["halo"]].mean()),
        "crease": 100 * float(D[m["crease"]].mean()),
        "flat": 100 * float(D[m["flat"]].mean()),
        "mean": 100 * float(D[m["valid"]].mean()),
    }
    if ref:
        rr = load_runs(ref, res, sc, dep)
        if rr:
            r["err"] = 100 * float(np.abs(ao - rr[-1])[m["valid"]].mean())
    tj = f"{Q}/runs/{tag}/{res}/{sc}/{dep}/ao/timing.json"
    if os.path.exists(tj):
        r["ms"] = json.load(open(tj))["median_ms"]
    return r


def main():
    args = sys.argv[1:]
    ref, res = None, "1080"
    if "--ref" in args:
        i = args.index("--ref")
        ref = args[i + 1]
        del args[i:i + 2]
    if "--res" in args:
        i = args.index("--res")
        res = args[i + 1]
        del args[i:i + 2]
    out = {}
    keys = ["noise", "stair", "flicker", "err", "halo", "crease", "flat", "ms"]
    print(f"{'case':40s} " + " ".join(f"{k:>7s}" for k in keys))
    for dep in ("v6", "real"):
        avg = {}
        for tag in args:
            scenes = sorted(os.listdir(f"{Q}/runs/{tag}/{res}"))
            acc = []
            for sc in scenes:
                r = metrics(tag, res, sc, dep, ref)
                if r is None:
                    continue
                out[f"{tag}/{res}/{sc}/{dep}"] = r
                acc.append(r)
                print(f"{tag + '/' + sc + '/' + dep:40s} " + " ".join(f"{r.get(k, float('nan')):7.3f}" for k in keys))
            if acc:
                mean = {k: float(np.nanmean([a.get(k, np.nan) for a in acc])) for k in keys}
                avg[tag] = mean
                out[f"{tag}/{res}/MEAN/{dep}"] = mean
        for tag, mean in avg.items():
            print(f"{'MEAN ' + tag + '/' + dep:40s} " + " ".join(f"{mean[k]:7.3f}" for k in keys))
        print()
    json.dump(out, open(f"{Q}/metrics_{res}_{'_'.join(args)}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
