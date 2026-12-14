# SPDX-License-Identifier: MIT-0
"""AO temporal QA on a panning clip (docs/screenspace.md "AO quality").

  ao_pan.py prep SEQDIR OUT FIRST COUNT
      SEQDIR = a motion-eval sequence (seq-NNNNNN.png, _invdepth.npy, _flow.npy,
      _valid.png; e.g. ~/.cache/refrakt/rate-eval/seq/pan-badlands). Writes
      OUT/<id>.png (colour), OUT/<id>_eng.npy (engine depth in refrakt's format:
      affine 1/z, 99th percentile of frame FIRST = 1, ratio 40), OUT/<id>_v6.npy
      (v6 model output at the model size, normalised like refraktd, CPU),
      OUT/<id>_flow.npy, OUT/<id>_valid.png.
  ao_pan.py score OUT RUN [RUN ...]
      RUN = a refrakt-ss-eval output dir of the clip (AO-only, every record saved).
      flicker = mean |AO_t - AO_t-1(p + flow_t(p))| (points) over pixels that are
      valid, on screen and not disoccluded (engine inverse depth of t vs the
      warped t-1 within 2 %), frames after an 8-frame warm-up.
      err = mean |AO_t - REF_t| for frames with a reference (RUN_ref/<id>.npy,
      a converged static render of that frame): lag / ghosting / noise.
"""
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RATIO = 40.0


def prep(seq, out, first, count):
    sys.path.insert(0, os.path.join(HERE, "..", "depth-flicker"))
    import flicker as fl  # noqa: E402
    import pipeline as pl  # noqa: E402

    os.makedirs(out, exist_ok=True)
    dm = pl.Daemon(fl.MODEL_NAMES["v6"])
    p99 = None
    for k in range(first, first + count):
        sid = f"seq-{k:06d}"
        c = cv2.imread(f"{seq}/{sid}.png")
        d = np.load(f"{seq}/{sid}_invdepth.npy").astype(np.float32)
        v = cv2.imread(f"{seq}/{sid}_valid.png", 0) > 127
        if p99 is None:
            p99 = np.percentile(d[v], 99)
        s = np.where(v, d / p99, 0.0)
        eng = np.clip((s - 1.0 / RATIO) / (1.0 - 1.0 / RATIO), 0, 1).astype(np.float32)
        H, W = c.shape[:2]
        mw, mh = pl.model_size_for(W, H)
        rgba = cv2.cvtColor(c, cv2.COLOR_BGR2RGBA)
        guide = pl.downscale(rgba.astype(np.float32) / 255.0, mw, mh)
        np.save(f"{out}/{sid}_v6.npy", dm.normalise(dm.raw(guide)))
        np.save(f"{out}/{sid}_eng.npy", eng)
        np.save(f"{out}/{sid}_flow.npy", np.load(f"{seq}/{sid}_flow.npy").astype(np.float32))
        cv2.imwrite(f"{out}/{sid}_valid.png", v.astype(np.uint8) * 255)
        cv2.imwrite(f"{out}/{sid}.png", c)
        print(sid, flush=True)


def warp(img, flow):
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    mx, my = xx + flow[..., 0], yy + flow[..., 1]
    inb = (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), inb


def score(out, runs):
    for run in [r for r in runs if os.path.isdir(r) and not r.rstrip("/").endswith("_ref")]:
        files = sorted(glob.glob(f"{run}/*.npy"))
        # index_id.npy; keep the last record per id
        last = {}
        for f in files:
            idx, sid = os.path.basename(f)[:-4].split("_", 1)
            last[sid] = f
        ids = sorted(last)
        fl, er = [], []
        prev = None
        for n, sid in enumerate(ids):
            ao = np.load(last[sid]).astype(np.float32)
            if prev is not None and n >= 8:
                flow = np.load(f"{out}/{sid}_flow.npy")
                d1 = np.load(f"{out}/{sid}_eng.npy")
                d0 = np.load(f"{out}/{ids[n - 1]}_eng.npy")
                v = cv2.imread(f"{out}/{sid}_valid.png", 0) > 127
                wa, inb = warp(prev, flow)
                wd, _ = warp(d0, flow)
                ok = v & inb & (np.abs(wd - d1) < 0.02 * np.maximum(d1, 1e-3)) & (d1 > 0.02)
                fl.append(100 * float(np.abs(ao - wa)[ok].mean()))
            ref = f"{run}_ref/{sid}.npy"
            if os.path.exists(ref):
                r = np.load(ref).astype(np.float32)
                v = cv2.imread(f"{out}/{sid}_valid.png", 0) > 127
                er.append(100 * float(np.abs(ao - r)[v].mean()))
            prev = ao
        print(f"{run:60s} flicker {np.mean(fl):6.3f}  err {np.mean(er) if er else float('nan'):6.3f}  "
              f"(frames {len(fl)}, refs {len(er)})")


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        score(sys.argv[2], sys.argv[3:])
