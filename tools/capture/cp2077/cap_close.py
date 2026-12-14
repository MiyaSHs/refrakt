# SPDX-License-Identifier: MIT-0
"""Cap "wall in the face" frames per ingested Cyberpunk session: frames where more than 40 % of the valid pixels
are nearer than ~0.8 m (affine inverse depth = raw reversed-Z > 0.025; a wall filling the view at arm's length
reads 0.03-0.05). At most --keep (default 8 %) of the session's frames may be like that; the excess is
pruned evenly spaced (prune.py: records + files, logged in pruned.jsonl).

    cap_close.py SESSION [--keep 0.08] [--data ~/.cache/refrakt/datasets/cp2077]
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

T_NEAR, FRAC = 0.025, 0.4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--keep", type=float, default=0.08)
    ap.add_argument("--data", default=os.path.expanduser("~/.cache/refrakt/datasets/cp2077"))
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(os.path.join(a.data, "meta.jsonl")) if a.session in l]
    recs = sorted([r for r in recs if r.get("session") == a.session], key=lambda r: r["t"])
    close = []
    for r in recs:
        inv = np.asarray(np.load(os.path.join(a.data, r["id"] + "_invdepth.npy"), mmap_mode="r")[::8, ::8], np.float32)
        v = inv > 0
        if v.any() and (inv[v] > T_NEAR).mean() > FRAC:
            close.append(r["src_frame"])
    allow = int(a.keep * len(recs))
    if len(close) <= allow:
        print(f"  close-wall frames: {len(close)} of {len(recs)} (cap {allow}): none pruned")
        return
    keep = set(close[int(i * len(close) / allow)] for i in range(allow)) if allow else set()
    drop = [f for f in close if f not in keep]
    print(f"  close-wall frames: {len(close)} of {len(recs)} (cap {allow}): pruning {len(drop)}")
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "prune.py"), a.session,
                    "--src-frames", ",".join(map(str, drop)), "--data", a.data], stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
