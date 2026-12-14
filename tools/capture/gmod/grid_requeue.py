# SPDX-License-Identifier: MIT-0
"""Undo glass-grid invalidation at depth edges in already built frames: cells the old grid check flagged
(edge_px=0) but the edge-tolerant one does not get their pixels back as valid (where depth exists).

    python grid_requeue.py [--dry] [--limit N]
"""
import fcntl
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import depth_qc  # noqa: E402

H = os.path.expanduser("~")
D = H + "/.cache/refrakt/datasets/gmod-anime"


def main():
    dry = "--dry" in sys.argv
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 10 ** 9
    meta = [json.loads(l) for l in open(D + "/meta.jsonl")]
    by = {}
    for r in meta:
        by.setdefault(r["session"].split("__")[2], {})[r["src_frame"]] = r
    n = nfix = px = 0
    vf = {}
    for lp in sorted(glob.glob(H + "/.cache/refrakt/train-gmod/rec*/gmod.exe-*/lua_shots.jsonl")):
        S = os.path.dirname(lp)
        tag = S.rsplit("-", 1)[1]
        if tag not in by or not os.path.exists(S + "/shot_frames.jsonl"):
            continue
        shots = {}
        for l in open(lp):
            try:
                s = json.loads(l); shots[s["k"]] = s
            except ValueError:
                pass
        for l in open(S + "/shot_frames.jsonl"):
            if n >= lim:
                break
            x = json.loads(l)
            r, s = by[tag].get(x["frame"]), shots.get(x["k"])
            if not r or not s or not s.get("grid"):
                continue
            ip, vp = D + "/" + r["id"] + "_invdepth.npy", D + "/" + r["id"] + "_valid.png"
            if not os.path.exists(ip) or not os.path.exists(vp):
                continue
            inv = np.load(ip)
            n += 1
            old, _ = depth_qc.grid_check(inv, s["grid"], edge_px=0)
            new, _ = depth_qc.grid_check(inv, s["grid"])
            back = old & ~new & (inv > 0)
            if back.any():
                vm = np.asarray(Image.open(vp)).copy()
                k = int((back & (vm == 0)).sum())
                if k:
                    nfix += 1; px += k
                    if not dry:
                        vm[back] = 255
                        Image.fromarray(vm).save(vp)
                        vf[r["id"]] = round(float((vm > 0).mean()), 4)
    print("frames checked", n, "frames with restored pixels", nfix, "pixels", px)
    if dry or not vf:
        return
    lock = open(D + "/.build.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX)  # meta rewrite: not while a build runs
    meta = [json.loads(l) for l in open(D + "/meta.jsonl")]
    for r in meta:
        if r["id"] in vf:
            r["valid_frac"] = vf[r["id"]]
    with open(D + "/meta.jsonl.tmp", "w") as f:
        for r in meta:
            f.write(json.dumps(r) + "\n")
    os.replace(D + "/meta.jsonl.tmp", D + "/meta.jsonl")


if __name__ == "__main__":
    main()
