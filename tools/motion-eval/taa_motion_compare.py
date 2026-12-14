# SPDX-License-Identifier: MIT-0
"""Run the TAA blend (CPU copy of effects/temporal/shaders/taa.comp: YCoCg variance clip + luma-weighted
blend, bilinear history) over one clip of consecutive GMod GT pairs (gmod_flow_gt.py --stride 1) with
the motion of several backends, and score the result against the real GT (8-bit levels):

  ghost_disocc  mean |after - before| on GT disocclusions (no valid history: truth = current frame)
  ghost_edge    same on a 2 px band around depth edges
  ghost_char    same on the moving characters (GT-invalid, not disoccluded, not sky)
  shimmer       mean |after_t - warpGT(after_t-1)| on high-detail static pixels; shimmer_in = same for input
  detail        mean |laplacian(after)| / mean |laplacian(before)| on the same pixels (1 = no blur)

Also writes a before/after crop sheet (same frame, same crop, one column per backend).

    taa_motion_compare.py --dataset GT --clip SESSION:CLIP --pred compute=DIR --pred engine=DIR
                          [--crop x,y,w,h] [--sheet OUT.png] [--weight 0.9] [--gamma 1.25]
"""
import argparse
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

M = np.array([[0.25, 0.5, 0.25], [0.5, 0.0, -0.5], [-0.25, 0.5, -0.25]])


def ycocg(c):
    return c @ M.T


def rgb(y):
    t = y[..., 0] - y[..., 2]
    return np.stack([t + y[..., 1], y[..., 0] + y[..., 2], t - y[..., 1]], -1)


def box3(a):
    return ndimage.uniform_filter(a, size=(3, 3, 1), mode="nearest")


def warp(img, flow):
    """img sampled at p + flow (bilinear, clamped), and the inside mask."""
    h, w = img.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    X, Y = xs + flow[..., 0], ys + flow[..., 1]
    out = np.stack([ndimage.map_coordinates(img[..., c], [Y, X], order=1, mode="nearest") for c in range(3)], -1)
    return out, (X >= -0.5) & (X <= w - 0.5) & (Y >= -0.5) & (Y <= h - 0.5)


def blend(cur, hist, wgt, gamma):
    c = ycocg(cur)
    mean = box3(c)
    sigma = np.sqrt(np.maximum(box3(c * c) - mean * mean, 0))
    ext = np.maximum(gamma * sigma, 1.0 / 1024)
    hh = ycocg(hist)
    r = hh - mean
    m = np.max(np.abs(r) / ext, -1, keepdims=True)
    hh = np.where(m > 1, mean + r / np.maximum(m, 1e-9), hh)
    wc = (1 - wgt)[..., None] / (1 + np.maximum(c[..., :1], 0))
    wh = wgt[..., None] / (1 + np.maximum(hh[..., :1], 0))
    return np.maximum(rgb((c * wc + hh * wh) / np.maximum(wc + wh, 1e-6)), 0)


def lap(g):
    return np.abs(ndimage.laplace(g, mode="nearest"))


def load(ds, pid, suffix, kind="img"):
    p = os.path.join(ds, pid + suffix)
    if kind == "img":
        return np.asarray(Image.open(p).convert("RGB"), np.float64) / 255.0
    if kind == "mask":
        return np.asarray(Image.open(p)) > 127
    return np.load(p).astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--clip", required=True, help="SESSION:CLIP")
    ap.add_argument("--pred", action="append", required=True, help="NAME=DIR with <id>_mv.npy")
    ap.add_argument("--crop", default="")
    ap.add_argument("--sheet", default="")
    ap.add_argument("--weight", type=float, default=0.9)
    ap.add_argument("--gamma", type=float, default=1.25)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    sess, clip = a.clip.rsplit(":", 1)
    meta = [json.loads(l) for l in open(os.path.join(a.dataset, "meta.jsonl"))]
    seq = sorted((m for m in meta if m["session"] == sess and str(m["clip"]) == clip), key=lambda m: m["src_frame"])
    # consecutive runs only (pair k's prev frame must be pair k-1's current frame)
    runs, run = [], []
    for m in seq:
        if run and m["src_frame_prev"] != run[-1]["src_frame"]:
            runs.append(run)
            run = []
        run.append(m)
    runs.append(run)
    seq = max(runs, key=len)
    preds = dict(p.split("=", 1) for p in a.pred)
    print(f"clip {a.clip}: {len(seq)} consecutive pairs ({seq[0]['src_frame']}..{seq[-1]['src_frame']})")
    res = {k: {"hist": None, "prev_after": None, "acc": {}} for k in preds}
    last = {}
    for k_i, m in enumerate(seq):
        pid = m["id"]
        cur = load(a.dataset, pid, ".png")
        gt = load(a.dataset, pid, "_flow.npy", "npy")
        valid = load(a.dataset, pid, "_valid.png", "mask")
        occ = load(a.dataset, pid, "_occ.png", "mask")
        inv = load(a.dataset, pid, "_invdepth.npy", "npy")
        sky = ~(inv > 0)
        g = cur.mean(-1)
        li = lap(g)
        detail_px = valid & (li > np.percentile(li[valid], 80)) if valid.any() else valid
        d = np.where(inv > 0, 1.0 / np.maximum(inv, 1e-12), 1e9)
        ld = np.log(d)
        edge = ndimage.maximum_filter(np.abs(ld - ndimage.uniform_filter(ld, 3)) > 0.05, size=5) & ~sky
        char = ~valid & ~occ & ~sky
        for name, d_ in preds.items():
            r = res[name]
            if r["hist"] is None:
                after = cur
            else:
                mv = np.load(os.path.join(d_, pid + "_mv.npy")).astype(np.float64)
                hist, inside = warp(r["hist"], mv)
                after = blend(cur, hist, np.where(inside, a.weight, 0.0), a.gamma)
                acc = r["acc"]
                diff = np.abs(after - cur).mean(-1) * 255

                def add(key, mask, val):
                    s, n = acc.get(key, (0.0, 0))
                    acc[key] = (s + float(val[mask].sum()), n + int(mask.sum()))

                add("ghost_disocc", occ, diff)
                add("ghost_edge", edge, diff)
                add("ghost_char", char, diff)
                pa, ins = warp(r["prev_after"], gt)
                add("shimmer", detail_px & ins, np.abs(after - pa).mean(-1) * 255)
                pb, _ = warp(r["prev_before"], gt)
                add("shimmer_in", detail_px & ins, np.abs(cur - pb).mean(-1) * 255)
                add("lap_after", detail_px, lap(after.mean(-1)))
                add("lap_before", detail_px, li)
            r["hist"], r["prev_after"], r["prev_before"] = after, after, cur
            last[name] = after
        last["before"] = cur
        print(f"  {k_i} {pid}", flush=True)
    out = {}
    for name, r in res.items():
        acc = {k: s / max(n, 1) for k, (s, n) in r["acc"].items()}
        o = {k: round(acc[k], 3) for k in ("ghost_disocc", "ghost_edge", "ghost_char", "shimmer", "shimmer_in")}
        o["shimmer_ratio"] = round(acc["shimmer"] / max(acc["shimmer_in"], 1e-9), 3)
        o["detail"] = round(acc["lap_after"] / max(acc["lap_before"], 1e-9), 3)
        out[name] = o
        print(name, json.dumps(o))
    if a.json:
        json.dump({"clip": a.clip, "pairs": len(seq), "last": seq[-1]["id"], "scores": out}, open(a.json, "w"), indent=1)
    if a.sheet:
        h, w = last["before"].shape[:2]
        x, y, cw, ch = (int(v) for v in a.crop.split(",")) if a.crop else (w // 2 - 160, h // 2 - 90, 320, 180)
        cols = ["before"] + list(preds)
        tiles = [Image.fromarray((np.clip(last[c][y:y + ch, x:x + cw], 0, 1) * 255 + 0.5).astype(np.uint8))
                 .resize((cw * 3, ch * 3), Image.NEAREST) for c in cols]
        sheet = Image.new("RGB", (cw * 3 * len(cols) + 8 * (len(cols) - 1), ch * 3), (40, 40, 40))
        for i, t in enumerate(tiles):
            sheet.paste(t, (i * (cw * 3 + 8), 0))
        sheet.save(a.sheet)
        print("sheet:", a.sheet, "columns:", " | ".join(cols), f"crop {x},{y},{cw},{ch} of {seq[-1]['id']}")


if __name__ == "__main__":
    main()
