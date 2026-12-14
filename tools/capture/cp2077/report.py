# SPDX-License-Identifier: MIT-0
"""Counts and a QA sheet for the Cyberpunk 2077 dataset.

    report.py [--data ~/.cache/refrakt/datasets/cp2077] [--since-tag shot] [--sheet OUT.jpg] [--n 12]

Counts frames per district (first token of map), indoor/outdoor (cp_indoor tag), time of day, shot kind and
split (split.json). --since-tag counts only records carrying cp_<tag> (the frames of the 2026-12-11 capture);
--sheet writes N random such frames as RGB | inverse depth rows (2 columns of pairs).
"""
import argparse
import collections
import json
import os
import random

import numpy as np
from PIL import Image


def colourise(inv, valid):
    v = np.log(inv[valid])
    if v.size < 16:
        return np.zeros(inv.shape + (3,), np.uint8)
    lo, hi = np.percentile(v, [1, 99])
    x = np.clip((np.log(np.maximum(inv, 1e-12)) - lo) / max(hi - lo, 1e-6), 0, 1)  # log inverse depth
    # simple magma-like ramp: dark purple (far) -> orange -> yellow (near)
    r = np.clip(1.6 * x, 0, 1)
    g = np.clip(1.6 * x - 0.6, 0, 1)
    b = np.clip(0.5 + 0.5 * np.sin(np.pi * (x * 1.2 + 0.1)), 0, 1) * (1 - 0.6 * x)
    out = (np.stack([r, g, b], -1) * 255).astype(np.uint8)
    out[~valid] = (40, 90, 40)  # invalid (sky / clipped): green
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/.cache/refrakt/datasets/cp2077"))
    ap.add_argument("--since-tag", default="shot")
    ap.add_argument("--sheet")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(os.path.join(a.data, "meta.jsonl")) if l.strip()]
    split = json.load(open(os.path.join(a.data, "split.json")))
    test = set(split.get("test", []))
    new = [r for r in recs if ("cp_" + a.since_tag) in r] if a.since_tag else recs
    print(f"all {len(recs)} frames, new {len(new)}")
    for name, key in (("district", lambda r: r["map"].split("-")[0]),
                      ("indoor", lambda r: "indoor" if r.get("cp_indoor") == "1" else "outdoor"),
                      ("time of day", lambda r: r.get("cp_tod", "?")),
                      ("weather", lambda r: r.get("cp_weather", "?")),
                      ("shot", lambda r: r.get("cp_shot", "?")),
                      ("split", lambda r: "test" if r["map"] in test else "train")):
        c = collections.Counter(key(r) for r in new)
        print(f"  {name}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1])))
    c = collections.Counter(r["map"] for r in new)
    print("  scenes: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    if a.sheet and new:
        rnd = random.Random(a.seed)
        # spread over scenes: one frame per scene round-robin
        by = collections.defaultdict(list)
        for r in new:
            by[r["map"]].append(r)
        maps = list(by)
        rnd.shuffle(maps)
        pick = []
        while len(pick) < min(a.n, len(new)):
            for m in maps:
                if by[m] and len(pick) < a.n:
                    pick.append(by[m].pop(rnd.randrange(len(by[m]))))
        tw, th = 480, 270
        rows = []
        for r in pick:
            st = os.path.join(a.data, r["id"])
            rgb = Image.open(st + ".png").convert("RGB").resize((tw, th), Image.BILINEAR)
            inv = np.asarray(np.load(st + "_invdepth.npy", mmap_mode="r")[::4, ::4], np.float32)
            valid = inv > 0
            d = Image.fromarray(colourise(inv, valid)).resize((tw, th), Image.NEAREST)
            pair = Image.new("RGB", (2 * tw, th))
            pair.paste(rgb, (0, 0))
            pair.paste(d, (tw, 0))
            rows.append(pair)
        cols = 2
        nr = (len(rows) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 2 * tw + (cols - 1) * 8, nr * th + (nr - 1) * 4), (255, 255, 255))
        for i, p in enumerate(rows):
            sheet.paste(p, ((i % cols) * (2 * tw + 8), (i // cols) * (th + 4)))
        os.makedirs(os.path.dirname(os.path.abspath(a.sheet)), exist_ok=True)
        sheet.save(a.sheet, quality=88)
        print("sheet:", a.sheet, "=", ", ".join(r["id"] for r in pick))


if __name__ == "__main__":
    main()
