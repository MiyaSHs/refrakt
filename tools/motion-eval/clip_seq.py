# SPDX-License-Identifier: MIT-0
"""Pick one clip of a <game>-flow dataset and lay its current frames out as an image sequence
(symlinks 000000.png ...) for a player (mpv mf://) under gamescope, e.g. for hook before/after dumps.

    clip_seq.py DATASET OUT_DIR [--path orbit] [--min 20]   -> prints the chosen session/clip
"""
import argparse
import collections
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--path", default="")
    ap.add_argument("--min", type=int, default=20)
    a = ap.parse_args()
    meta = [json.loads(l) for l in open(os.path.join(a.dataset, "meta.jsonl"))]
    groups = collections.defaultdict(list)
    for m in meta:
        if a.path and m.get("path") != a.path:
            continue
        groups[(m.get("session"), m.get("clip"))].append(m)
    best = max(groups.values(), key=len)
    if len(best) < a.min:
        raise SystemExit(f"no clip with >= {a.min} frames")
    best.sort(key=lambda m: m.get("frame", m.get("src_frame")))
    os.makedirs(a.out, exist_ok=True)
    for i, m in enumerate(best):
        dst = os.path.join(a.out, f"{i:06d}.png")
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.join(a.dataset, m["id"] + ".png"), dst)
    print(best[0].get("session"), best[0].get("clip"), best[0].get("path"), len(best), "frames")


if __name__ == "__main__":
    main()
