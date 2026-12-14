# SPDX-License-Identifier: MIT-0
"""Ingest finished Palworld scenes (scenes.jsonl windows) into the refrakt dataset, delete their raw dumps,
and rewrite split.json.

    pal_ingest.py [--scenes scenes.jsonl] [--out ~/.cache/refrakt/datasets/palworld] [--test seg05,seg09]
                  [--keep-raw]

A scene is ingested once both its start and end marks exist. Raw dumps of frames outside every scene
(menus, loading, walking between scenes) are deleted too once a later scene has been ingested.
Depth: UE5 reversed-Z with an infinite far plane, so raw z is already proportional to 1/depth
(depth_kind affine_inv). Render scale: depth is 1440x812 (TSR 75 %), colour 1920x1080 is resized.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.join(HERE, "..", "..", "..", "ml")
PY = os.path.expanduser("~/.cache/refrakt/ml-venv/bin/python")


def windows(path):
    starts, out = {}, []
    for line in open(path):
        r = json.loads(line)
        if "start" in r:
            starts[r["map"]] = r["start"]
        elif "end" in r and r["map"] in starts:
            s = starts.pop(r["map"])
            if s[0] == r["end"][0]:
                out.append((r["map"], s[0], s[1], r["end"][1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default=os.path.expanduser("~/.cache/refrakt/palworld-scratch/scenes.jsonl"))
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/refrakt/datasets/palworld"))
    ap.add_argument("--stage", default=os.path.expanduser("~/.cache/refrakt/palworld-scratch/stage"))
    ap.add_argument("--test", default="")
    ap.add_argument("--keep-raw", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    done_p = os.path.join(a.out, "ingested.json")
    done = json.load(open(done_p)) if os.path.exists(done_p) else {}
    for name, fpath, lo, hi in windows(a.scenes):
        if name in done:
            continue
        sess = os.path.dirname(fpath)
        lines = open(fpath).read().splitlines()[lo:hi]
        d = os.path.join(a.stage, name)
        os.makedirs(d, exist_ok=True)
        info = json.load(open(os.path.join(sess, "session.json")))
        info.update(slug="palworld", map=name, reversed_z=True)
        json.dump(info, open(os.path.join(d, "session.json"), "w"))
        with open(os.path.join(d, "frames.jsonl"), "w") as fo:
            for l in lines:
                fr = json.loads(l)
                for k in ("color", "depth", "scene"):
                    if k in fr:
                        dst = os.path.join(d, fr[k]["file"])
                        if not os.path.lexists(dst):
                            os.symlink(os.path.join(sess, fr[k]["file"]), dst)
                fo.write(l + "\n")
        r = subprocess.run([PY, "-m", "refrakt_ml.ingest", d, "--out", a.out, "--map", name], cwd=ML,
                           capture_output=True, text=True)
        print(r.stdout.strip(), r.stderr.strip()[-500:], flush=True)
        if r.returncode:
            sys.exit(f"ingest failed for {name}")
        kept = sum(1 for l in open(os.path.join(a.out, "meta.jsonl")) if json.loads(l)["map"] == name)
        done[name] = {"session": sess, "frames": [lo, hi], "captures": hi - lo, "kept": kept}
        json.dump(done, open(done_p, "w"), indent=1)
        if not a.keep_raw:  # this scene and everything recorded before it in the same session
            for l in open(fpath).read().splitlines()[:hi]:
                fr = json.loads(l)
                for k in ("color", "depth", "scene"):
                    if k in fr:
                        try:
                            os.remove(os.path.join(sess, fr[k]["file"]))
                        except OSError:
                            pass
            subprocess.run(["rm", "-rf", d])
    test = [t for t in a.test.split(",") if t]
    maps = sorted(done)
    split = {"test": [m for m in maps if m in test], "train": [m for m in maps if m not in test],
             "frames": {m: done[m]["kept"] for m in maps},
             "note": "Palworld new single-player world; scenes are consecutive travel segments (~6 min each) "
                     "through different areas; test = held-out segments far from the training ones. "
                     "Depth: UE5 reversed-Z infinite far (affine_inv), rendered at 1440x812 (TSR 75 %)."}
    json.dump(split, open(os.path.join(a.out, "split.json"), "w"), indent=1)
    print("total kept", sum(done[m]["kept"] for m in maps), "train", split["train"], "test", split["test"])


if __name__ == "__main__":
    main()
