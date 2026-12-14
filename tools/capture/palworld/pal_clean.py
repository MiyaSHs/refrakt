# SPDX-License-Identifier: MIT-0
"""Drop Palworld dataset frames whose colour is covered by a full-screen overlay: the red "DEFEAT"
screen (death) — the depth behind it is real but the image is not the scene.

    pal_clean.py DATASET [--apply]     (prints the frames it would drop; --apply deletes them and
                                         rewrites meta.jsonl, split.json frame counts)
"""
import argparse
import json
import os

import numpy as np
from PIL import Image


def defeat_score(rgb):
    h, w = rgb.shape[:2]
    if rgb[..., :3].mean() > 70:  # the defeat screen darkens everything (the player's red hair does not)
        return 0.0
    c = rgb[int(h * .30):int(h * .42), int(w * .38):int(w * .62)].astype(np.int16)
    return float(((c[..., 0] > 150) & (c[..., 1] < 70) & (c[..., 2] < 80)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--thresh", type=float, default=0.03)
    a = ap.parse_args()
    mp = os.path.join(a.dataset, "meta.jsonl")
    recs = [json.loads(l) for l in open(mp) if l.strip()]
    drop = set()
    for r in recs:
        if r.get("overlay_checked"):
            continue
        s = defeat_score(np.asarray(Image.open(os.path.join(a.dataset, r["id"] + ".png"))))
        if s > a.thresh:
            drop.add(r["id"])
        r["overlay_checked"] = True
    by = {}
    for r in recs:
        if r["id"] in drop:
            by[r["map"]] = by.get(r["map"], 0) + 1
    print("drop", len(drop), by)
    if not a.apply:
        return
    keep = [r for r in recs if r["id"] not in drop]
    ids = {r["id"] for r in keep}
    for r in keep:
        if r.get("prev") and r["prev"] not in ids:
            r["prev"] = None
    for i in drop:
        for suf in (".png", "_invdepth.npy", "_valid.png"):
            try:
                os.remove(os.path.join(a.dataset, i + suf))
            except OSError:
                pass
    with open(mp + ".tmp", "w") as f:
        for r in keep:
            f.write(json.dumps(r) + "\n")
    os.replace(mp + ".tmp", mp)
    sp = os.path.join(a.dataset, "split.json")
    if os.path.exists(sp):
        s = json.load(open(sp))
        s["frames"] = {m: sum(1 for r in keep if r["map"] == m) for m in s.get("frames", {})}
        json.dump(s, open(sp, "w"), indent=1)
    dp = os.path.join(a.dataset, "ingested.json")
    if os.path.exists(dp):
        d = json.load(open(dp))
        for m in d:
            d[m]["kept"] = sum(1 for r in keep if r["map"] == m)
        json.dump(d, open(dp, "w"), indent=1)
    print("kept", len(keep))


if __name__ == "__main__":
    main()
