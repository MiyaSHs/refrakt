# SPDX-License-Identifier: MIT-0
"""Score temporal effects (taa / accumulate) run in the gamescope hook against REAL GMod ground truth.

Input: hook_replay.sh runs with REFRAKT_GS_DUMP_COUNT=K (before_NNN.ppm = hook input, after_NNN.ppm =
effect output, K consecutive hooked frames) of a clip_seq.py sequence whose frames are gmod-clips
samples. The GT motion between any two sequence frames is the reprojection of the recorded depth
(<id>_invdepth.npy) through the recorded Lua camera poses (lua_poses.jsonl) - engine data only.

Per run (all errors in 8-bit units of the dumped frames):
  ghost_disocc   mean |after - before| on disoccluded pixels (no valid history: truth = current frame)
  ghost_edge     same on a 2 px band around all depth edges (silhouettes and the see-through grating)
  ghost_char     same on depth edges / disocclusions inside the character models' screen boxes
  shimmer        mean |after_t - warpGT(after_t-1)| on high-detail static surfaces (the grating),
                 i.e. temporal flicker of the output along the true motion; shimmer_in = same for input
  shimmer_ratio  shimmer / shimmer_in (< 1: the effect stabilises, > 1: it adds flicker)
  detail         mean |laplacian(after)| / mean |laplacian(before)| on the same pixels (1 = no blur)

    temporal_gt_eval.py --seq SEQ --dataset gmod-clips --poses lua_poses.jsonl [--sheet OUT.png] RUN...
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "capture", "flow"))
from gmod_flow_gt import Cam, bilinear, box_rect, flow_gt, rect_mask  # noqa: E402
from replay_sheet import ppm  # noqa: E402

SCALE = 4  # matching works on a 4x box-downsampled grey image


def grey(a):
    return a[..., :3].mean(-1)


def small(g):
    h, w = g.shape[0] // SCALE * SCALE, g.shape[1] // SCALE * SCALE
    return g[:h, :w].reshape(h // SCALE, SCALE, w // SCALE, SCALE).mean((1, 3))


def norm(x):
    x = x - x.mean()
    return x / (np.linalg.norm(x) + 1e-9)


def lap(g):
    p = np.pad(g, 1, mode="edge")
    return np.abs(4 * g - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:])


def box(m, r):
    """binary dilation by a (2r+1)^2 box via integral image."""
    c = np.pad(m.astype(np.int32), ((r + 1, r), (r + 1, r))).cumsum(0).cumsum(1)
    s = c[2 * r + 1:, 2 * r + 1:] - c[:-2 * r - 1, 2 * r + 1:] - c[2 * r + 1:, :-2 * r - 1] + c[:-2 * r - 1, :-2 * r - 1]
    return s > 0


class Seq:
    def __init__(self, seq_dir, dataset, poses_path):
        self.files = sorted(glob.glob(os.path.join(seq_dir, "*.png")))
        self.ids = [os.path.basename(os.path.realpath(f))[:-4] for f in self.files]
        meta = {}
        with open(os.path.join(dataset, "meta.jsonl")) as f:
            for line in f:
                m = json.loads(line)
                meta[m["id"]] = m
        poses = {}
        with open(poses_path) as f:
            for line in f:
                p = json.loads(line)
                poses[p["frame"]] = p
        self.meta = [meta[i] for i in self.ids]
        self.cams = [Cam.from_pose(poses[m["frame"]]) for m in self.meta]
        self.chars = [poses[m["frame"]].get("chars", []) for m in self.meta]
        self.ds = dataset
        self.cache = None
        self._depth = {}
        self.sig = [norm(small(grey(np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0))) for f in self.files]

    def depth(self, j):
        if j not in self._depth:
            inv = np.load(os.path.join(self.ds, self.ids[j] + "_invdepth.npy")).astype(np.float64)
            with np.errstate(divide="ignore"):
                self._depth[j] = np.where(inv > 0, 1.0 / np.maximum(inv, 1e-12), np.inf)
            if len(self._depth) > 6:
                self._depth.pop(next(iter(self._depth)))
        return self._depth[j]

    def match(self, img):
        """sequence index of a dumped frame (max normalised correlation; gamma does not matter)."""
        s = norm(small(grey(img)))
        c = [float((s * q).sum()) for q in self.sig]
        j = int(np.argmax(c))
        return j, c[j]

    def gt(self, j, jp):
        """cached _gt(); the cache dir (--gt-cache) keys on the sequence ids."""
        if not self.cache:
            return self._gt(j, jp)
        f = os.path.join(self.cache, f"{self.ids[j]}__{self.ids[jp]}.npz")
        if os.path.isfile(f):
            z = np.load(f)
            return (None, z["valid"], z["disocc"], z["edge"], z["char"], z["xp"], z["yp"])
        r = self._gt(j, jp)
        os.makedirs(self.cache, exist_ok=True)
        np.savez(f, valid=r[1], disocc=r[2], edge=r[3], char=r[4], xp=r[5].astype(np.float32),
                 yp=r[6].astype(np.float32))
        return r

    def _gt(self, j, jp):
        """GT flow current j -> previous jp, valid (static, consistent), disoccluded, depth-edge band."""
        d, dp = self.depth(j), self.depth(jp)
        flow, cons, occ, inside, xp, yp = flow_gt(d, dp, self.cams[j], self.cams[jp])
        h, w = d.shape
        bar = np.zeros((h, w), bool)
        bar[:12, :140] = True  # Lua sync barcode
        lg = np.log(np.where(np.isfinite(d), d, 1e6))
        p = np.pad(lg, 1, mode="edge")
        jump = np.maximum.reduce([np.abs(lg - p[:-2, 1:-1]), np.abs(lg - p[2:, 1:-1]),
                                  np.abs(lg - p[1:-1, :-2]), np.abs(lg - p[1:-1, 2:])])
        edge = box(jump > 0.15, 2) & ~bar
        disocc = inside & ~cons & ~bar  # true disocclusion (screen-border entries excluded)
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        rects = [r for r in (box_rect(self.cams[j], c["aabb"][0], c["aabb"][1]) for c in self.chars[j]) if r and r != "all"]
        char = rect_mask(rects, gx, gy, 4)
        return flow, cons & ~bar, disocc, edge, char, xp, yp


def frames(run):
    d = os.path.join(run, "dump")
    n = len(glob.glob(os.path.join(d, "before_*.ppm")))
    return [(os.path.join(d, f"before_{k:03d}.ppm"), os.path.join(d, f"after_{k:03d}.ppm")) for k in range(n)]


def evaluate(seq, run, log):
    acc = {k: [] for k in ("ghost_disocc", "ghost_edge", "ghost_char", "shimmer", "shimmer_in", "detail", "change_static")}
    prev = None
    matched = []
    for bp, ap in frames(run):
        b, a = ppm(bp) * 255.0, ppm(ap) * 255.0
        j, corr = seq.match(b / 255.0)
        matched.append(j)
        if prev is not None and corr > 0.98 and prev[2] > 0.98 and 0 < j - prev[0] <= 2:  # skip repeats and the loop wrap
            jp, bprev, aprev = prev[0], prev[3], prev[4]
            flow, valid, disocc, edge, char, xp, yp = seq.gt(j, jp)
            ce = char & (edge | disocc)
            if ce.any():
                acc["ghost_char"].append(float(np.abs(a - b).mean(-1)[ce].mean()))
            if disocc.any():
                acc["ghost_disocc"].append(float(np.abs(a - b).mean(-1)[disocc].mean()))
            acc["ghost_edge"].append(float(np.abs(a - b).mean(-1)[edge].mean()))
            g = grey(b)
            L = lap(g)
            stat = valid & ~box(edge, 2)
            thr = np.percentile(L[stat], 80)
            hi = stat & (L > thr)  # high-detail static surfaces: the grating, panel lines
            wa = bilinear(aprev, xp, yp)
            wb = bilinear(bprev, xp, yp)
            acc["shimmer"].append(float(np.abs(a - wa).mean(-1)[hi].mean()))
            acc["shimmer_in"].append(float(np.abs(b - wb).mean(-1)[hi].mean()))
            acc["detail"].append(float(lap(grey(a))[hi].mean() / max(L[hi].mean(), 1e-6)))
            acc["change_static"].append(float(np.abs(a - b).mean(-1)[stat].mean()))
        prev = (j, None, corr, b, a)
    res = {k: (float(np.mean(v)) if v else None) for k, v in acc.items()}
    res["pairs"] = len(acc["shimmer"])
    if res["shimmer"] is not None:
        res["shimmer_ratio"] = res["shimmer"] / res["shimmer_in"]
    res["matched"] = matched
    log(f"{os.path.basename(run)}: {res['pairs']} pairs, seq frames {matched}")
    return res


def sheet(seq, runs, out, crop, log):
    """same sequence frame and the same crop for every run: before | after full + crop."""
    # the sequence frame present in every run (latest common one, so history has built up)
    sets = [{seq.match(ppm(bp))[0]: (bp, ap) for bp, ap in frames(r)} for r in runs]
    common = set.intersection(*[set(s) for s in sets])
    if not common:
        log("sheet: no sequence frame common to all runs")
        return
    j = max(common)
    x, y, cw, ch = crop
    W, H, C = 640, 360, 480
    img = Image.new("RGB", (W + 2 * C, len(runs) * (H + 20) + 20), (20, 20, 20))
    dr = ImageDraw.Draw(img)
    for k, t in enumerate([f"after, seq frame {j} ({seq.ids[j]})", "crop before", "crop after"]):
        dr.text(([0, W, W + C][k] + 4, 4), t, fill=(255, 255, 255))

    def im(arr, w, h):
        return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.LANCZOS)

    for r, (run, s) in enumerate(zip(runs, sets)):
        b, a = ppm(s[j][0]), ppm(s[j][1])
        yy = 20 + r * (H + 20)
        full = im(a, W, H)
        ImageDraw.Draw(full).rectangle([x * W // a.shape[1], y * H // a.shape[0], (x + cw) * W // a.shape[1],
                                        (y + ch) * H // a.shape[0]], outline=(255, 255, 0))
        img.paste(full, (0, yy))
        img.paste(im(b[y:y + ch, x:x + cw], C, H), (W, yy))
        img.paste(im(a[y:y + ch, x:x + cw], C, H), (W + C, yy))
        dr.text((4, yy + H + 3), os.path.basename(run.rstrip("/")), fill=(220, 220, 220))
    img.save(out)
    log(f"sheet: {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--poses", required=True)
    ap.add_argument("--json")
    ap.add_argument("--gt-cache", help="directory caching the GT per frame pair")
    ap.add_argument("--sheet")
    ap.add_argument("--crop", default="760,560,480,270", help="x,y,w,h of the sheet crop (frame px)")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args(argv)
    log = lambda m: print(m, flush=True)  # noqa: E731
    seq = Seq(a.seq, a.dataset, a.poses)
    seq.cache = a.gt_cache
    res = {os.path.basename(r.rstrip("/")): evaluate(seq, r, log) for r in a.runs}
    cols = ["ghost_disocc", "ghost_edge", "ghost_char", "shimmer", "shimmer_in", "shimmer_ratio", "detail", "change_static"]
    print("| run | pairs | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 2) + "|")
    for n, v in res.items():
        print(f"| {n} | {v['pairs']} | " + " | ".join("-" if v.get(c) is None else f"{v[c]:.3f}" for c in cols) + " |")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    if a.sheet:
        sheet(seq, a.runs, a.sheet, [int(v) for v in a.crop.split(",")], log)


if __name__ == "__main__":
    main()
