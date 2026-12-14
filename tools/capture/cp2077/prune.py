# SPDX-License-Identifier: MIT-0
"""Remove frames from the Cyberpunk 2077 dataset (records + files), e.g. map-view frames found after ingest.

    prune.py SESSION --src-frames 950-960,990 [--data ~/.cache/refrakt/datasets/cp2077] [--dry-run]

Takes $R/ingest.lock so no ingest appends to meta.jsonl meanwhile; rewrites meta.jsonl atomically.
Removed records are appended to DATA/pruned.jsonl.
"""
import argparse
import fcntl
import json
import os

R = os.environ.get("R", os.path.expanduser("~/.cache/refrakt/cp2077-run"))


def ranges(spec):
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--src-frames", required=True)
    ap.add_argument("--data", default=os.path.expanduser("~/.cache/refrakt/datasets/cp2077"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    want = ranges(a.src_frames)
    with open(os.path.join(R, "ingest.lock"), "a") as lk:
        if not os.environ.get("PRUNE_HAVE_LOCK"):  # set by callers that already hold it (ingest_scenes.py)
            fcntl.flock(lk, fcntl.LOCK_EX)
        mp = os.path.join(a.data, "meta.jsonl")
        lines = open(mp).read().splitlines(keepends=True)
        keep, gone = [], []
        for l in lines:
            r = json.loads(l) if l.strip() else None
            if r and r.get("session") == a.session and r.get("src_frame") in want:
                gone.append(r)
            else:
                keep.append(l)
        print(f"{a.session}: removing {len(gone)} frames: {[r['src_frame'] for r in gone]}")
        if a.dry_run or not gone:
            return
        tmp = mp + ".tmp"
        open(tmp, "w").writelines(keep)
        os.replace(tmp, mp)
        with open(os.path.join(a.data, "pruned.jsonl"), "a") as f:
            for r in gone:
                f.write(json.dumps(r) + "\n")
                for suf in (".png", "_invdepth.npy", "_valid.png", "_teacher.npy", "_tweight.png", "_tsrc.png"):
                    try:
                        os.remove(os.path.join(a.data, r["id"] + suf))
                    except FileNotFoundError:
                        pass


if __name__ == "__main__":
    main()
