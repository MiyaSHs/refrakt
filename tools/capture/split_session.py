# SPDX-License-Identifier: MIT-0
"""Split one injector recorder session into per-map sessions for refrakt_ml.ingest.

    python3 tools/capture/split_session.py SESSION_DIR MAPS_JSONL OUT_DIR [--near 7 --far 28378]

MAPS_JSONL is written by tf2_drive.py: {"map", "start": [frames.jsonl, line]} and
{"map", "end": [...]} records. Each OUT_DIR/<map>/ gets session.json (+ map, near, far),
the frames.jsonl lines in that map's window and symlinks to the raw dumps.
"""
import argparse
import json
import os


def windows(maps_jsonl, frames_path):
    starts, out = {}, []
    for line in open(maps_jsonl):
        r = json.loads(line)
        if "start" in r and os.path.samefile(r["start"][0], frames_path):
            starts[r["map"]] = r["start"][1]
        elif "end" in r and r["map"] in starts:
            out.append((r["map"], starts.pop(r["map"]), r["end"][1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("maps")
    ap.add_argument("out")
    ap.add_argument("--near", type=float)
    ap.add_argument("--far", type=float)
    a = ap.parse_args()
    sess = os.path.abspath(a.session)
    fpath = os.path.join(sess, "frames.jsonl")
    lines = open(fpath).read().splitlines()
    info = json.load(open(os.path.join(sess, "session.json")))
    for m, lo, hi in windows(a.maps, fpath):
        d = os.path.join(a.out, m)
        os.makedirs(d, exist_ok=True)
        meta = dict(info, map=m)
        if a.near:
            meta["near"] = a.near
        if a.far:
            meta["far"] = a.far
        json.dump(meta, open(os.path.join(d, "session.json"), "w"))
        with open(os.path.join(d, "frames.jsonl"), "w") as fo:
            for l in lines[lo:hi]:
                fr = json.loads(l)
                for k in ("color", "depth", "scene"):
                    if k in fr:
                        dst = os.path.join(d, fr[k]["file"])
                        if not os.path.lexists(dst):
                            os.symlink(os.path.join(sess, fr[k]["file"]), dst)
                fo.write(l + "\n")
        print(f"{m}: frames {lo}..{hi} ({hi - lo})")


if __name__ == "__main__":
    main()
