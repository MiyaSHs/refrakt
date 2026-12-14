# SPDX-License-Identifier: MIT-0
"""Synthetic motion dataset with exact ground truth, for testing the eval
plumbing (refrakt-motion-eval + metrics.py) when no engine-GT dataset exists.

Two integer-translated layers cut from real images: a panning background
(far, inverse depth 0.2) and a foreground (near, 0.8) made of a block and
thin bars, with per-frame varying velocities so the latency fit can tell lags
apart. Same on-disk layout as the engine datasets:
  <id>.png, <id>_prev.png, <id>_flow.npy (f16 HxWx2, current->previous px,
  prev = p + flow(p)), <id>_valid.png, <id>_invdepth.npy, <id>_occ.png, meta.jsonl

usage: make_synthetic.py OUT_DIR BG.png FG.png [--frames 24] [--size 1280x720]
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

BG_V = [(3, 1), (6, -2), (1, 0), (9, 3), (2, 2), (-4, 1), (12, -1), (0, 0)]
FG_V = [(-5, 2), (-12, 0), (-3, 4), (-20, -3), (7, 1), (-9, 6), (2, -2), (-15, 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("bg")
    ap.add_argument("fg")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--clip", default="synth")
    a = ap.parse_args()
    W, H = (int(v) for v in a.size.split("x"))
    os.makedirs(a.out, exist_ok=True)
    T = a.frames + 1  # frame 0 is only a _prev
    bpos = np.zeros((T, 2), int)
    gpos = np.zeros((T, 2), int)
    for t in range(1, T):
        bpos[t] = bpos[t - 1] + BG_V[t % len(BG_V)]
        gpos[t] = gpos[t - 1] + FG_V[t % len(FG_V)]
    pad = int(np.abs(bpos).max()) + 8
    bg = Image.open(a.bg).convert("RGB").resize((W + 2 * pad, H + 2 * pad), Image.BICUBIC)
    bg = np.asarray(bg)
    gpad = int(np.abs(gpos).max()) + 8
    fg = Image.open(a.fg).convert("RGB").resize((W + 2 * gpad, H + 2 * gpad), Image.BICUBIC)
    fg = np.asarray(fg)
    # foreground shape in its own coordinates (moves with gpos)
    shape = np.zeros((H + 2 * gpad, W + 2 * gpad), bool)
    oy, ox = gpad + H // 3, gpad + W // 2
    shape[oy:oy + H // 4, ox:ox + W // 6] = True            # block
    for k in range(6):                                       # thin bars 2..7 px
        x0 = gpad + W // 6 + k * 40
        shape[gpad + H // 5:gpad + H - H // 5, x0:x0 + 2 + k] = True
    shape[gpad + H // 2:gpad + H // 2 + 3, gpad + W // 8:gpad + W // 3] = True  # horizontal wire
    ys, xs = np.mgrid[0:H, 0:W]

    def frame(t):
        b = bg[pad + bpos[t][1] + ys, pad + bpos[t][0] + xs]
        fy, fx = gpad - gpos[t][1] + ys, gpad - gpos[t][0] + xs
        inside = (fy >= 0) & (fy < shape.shape[0]) & (fx >= 0) & (fx < shape.shape[1])
        m = np.zeros((H, W), bool)
        m[inside] = shape[fy[inside], fx[inside]]
        img = b.copy()
        img[m] = fg[fy[m], fx[m]]
        return img, m

    frames = [frame(t) for t in range(T)]
    meta = open(os.path.join(a.out, "meta.jsonl"), "w")
    for t in range(1, T):
        img, m = frames[t]
        _, mprev = frames[t - 1]
        flow = np.zeros((H, W, 2), np.float32)
        flow[~m] = bpos[t] - bpos[t - 1]
        flow[m] = gpos[t - 1] - gpos[t]
        qx = np.rint(xs + flow[..., 0]).astype(int)
        qy = np.rint(ys + flow[..., 1]).astype(int)
        inb = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < H)
        occ = ~inb.copy()
        qxc, qyc = np.clip(qx, 0, W - 1), np.clip(qy, 0, H - 1)
        occ |= (~m) & mprev[qyc, qxc]           # background hidden by the foreground at t-1
        occ |= m & ~mprev[qyc, qxc] & inb       # (exact for rigid fg: never true)
        inv = np.where(m, 0.8, 0.2 + 0.05 * ys / H).astype(np.float32)
        id_ = f"{a.clip}-{t:06d}"
        Image.fromarray(img).save(os.path.join(a.out, id_ + ".png"))
        Image.fromarray(frames[t - 1][0]).save(os.path.join(a.out, id_ + "_prev.png"))
        np.save(os.path.join(a.out, id_ + "_flow.npy"), flow.astype(np.float16))
        Image.fromarray(np.full((H, W), 255, np.uint8)).save(os.path.join(a.out, id_ + "_valid.png"))
        Image.fromarray((occ * 255).astype(np.uint8)).save(os.path.join(a.out, id_ + "_occ.png"))
        np.save(os.path.join(a.out, id_ + "_invdepth.npy"), inv.astype(np.float16))
        meta.write(json.dumps({"id": id_, "src_frame": t, "prev_frame": t - 1, "session": a.clip,
                               "clip": a.clip, "w": W, "h": H, "synthetic": True}) + "\n")
    meta.close()
    print(f"wrote {T - 1} frames to {a.out}")


if __name__ == "__main__":
    main()
