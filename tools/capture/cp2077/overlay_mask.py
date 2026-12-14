# SPDX-License-Identifier: MIT-0
"""Mask screen-fixed overlays that survive Cyberpunk's "whole HUD hidden" preset (phone message popups with
"T READ MESSAGE", fixer texts, quest pop-ups) in ingested frames: their pixels get valid = 0.

    overlay_mask.py SESSION [--data ~/.cache/refrakt/datasets/cp2077]

Works on the frames of one ingested session (meta "session"), in time order. In the popup zones (left middle
of the screen, x < 600, 480 <= y < 820, and the phone-call portrait, top left, at 1920x1080) a 16x16 block is "screen-fixed" when it is textured
(std > 12) and identical (mean |diff| < 2.5) to the same block in a neighbouring frame (<= 2.5 s apart)
while the whole frame changed (mean |diff| > 6), at most 60 % of the zone's textured blocks are the same and
the changed blocks changed a lot (mean |diff| > 8). 8 or more such blocks = an overlay: their bounding box,
grown by 24 px, is cleared in <id>_valid.png, in that frame and its two neighbours (fade in / out).
Masked ids are appended to DATA/overlay_masked.jsonl.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

B = 16
ZONES = ((480, 820, 0, 600, 8),   # (y0, y1, x0, x1, min blocks): message / job popups, left middle
         (96, 416, 0, 352, 6))    # phone call portrait, top left


def gray(path):
    return np.asarray(Image.open(path).convert("L"), np.float32)


def blocks(a):
    h, w = a.shape[0] // B * B, a.shape[1] // B * B
    return a[:h, :w].reshape(h // B, B, w // B, B).transpose(0, 2, 1, 3).reshape(h // B, w // B, B * B)


def static_blocks(g, gn, Y0, Y1, X0, X1):
    if g.shape != gn.shape:
        return None
    z, zn = g[Y0:Y1, X0:X1], gn[Y0:Y1, X0:X1]
    if np.abs(g[::4, ::4] - gn[::4, ::4]).mean() <= 6:
        return None  # the view barely moved: can't tell overlay from scene
    bz, bd = blocks(z), blocks(np.abs(z - zn))
    tex, same = bz.std(-1) > 12, bd.mean(-1) < 2.5
    hit = tex & same
    # an overlay sits on a moving view: most of the zone must have changed (a camera stuck against a wall
    # or a fence leaves the whole zone the same)
    if hit.sum() > 0.6 * max(tex.sum(), 1) or bd.mean(-1)[~same].mean() < 8 if (~same).any() else True:
        return None
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--data", default=os.path.expanduser("~/.cache/refrakt/datasets/cp2077"))
    ap.add_argument("--reset", action="store_true", help="first rebuild every _valid.png of the session from "
                    "invdepth > 0 (ingest's own mask: sky and near-clip are already 0 there)")
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(os.path.join(a.data, "meta.jsonl")) if a.session in l]
    recs = sorted([r for r in recs if r.get("session") == a.session], key=lambda r: r["t"])
    if not recs:
        return
    if a.reset:
        for r in recs:
            inv = np.load(os.path.join(a.data, r["id"] + "_invdepth.npy"), mmap_mode="r")
            Image.fromarray((np.asarray(inv) > 0).astype(np.uint8) * 255).save(
                os.path.join(a.data, r["id"] + "_valid.png"))
    G = [gray(os.path.join(a.data, r["id"] + ".png")) for r in recs]
    boxes = {}
    for i, r in enumerate(recs):
        for Y0, Y1, X0, X1, nmin in ZONES:
            hit = None
            for j in (i - 1, i + 1):
                if 0 <= j < len(recs) and abs(recs[j]["t"] - r["t"]) <= 2.5:
                    s = static_blocks(G[i], G[j], Y0, Y1, X0, X1)
                    if s is not None:
                        hit = s if hit is None else (hit | s)
            if hit is not None and hit.sum() >= nmin:
                ys, xs = np.nonzero(hit)
                box = (max(Y0 + ys.min() * B - 24, 0), min(Y0 + (ys.max() + 1) * B + 24, 1080),
                       max(X0 + xs.min() * B - 24, 0), min(X0 + (xs.max() + 1) * B + 24, 1920))
                for k in (i - 1, i, i + 1):
                    if 0 <= k < len(recs):
                        boxes.setdefault(k, []).append(box)
    for k, r in enumerate(recs):  # photo mode: its mouse cursor is parked in the bottom-right corner
        if r.get("cp_shot") == "photo":
            boxes.setdefault(k, []).append((1080 - 80, 1080, 1920 - 80, 1920))
    n = 0
    with open(os.path.join(a.data, "overlay_masked.jsonl"), "a") as log:
        for k, bl in sorted(boxes.items()):
            p = os.path.join(a.data, recs[k]["id"] + "_valid.png")
            v = np.array(Image.open(p))
            for y0, y1, x0, x1 in bl:
                v[y0:y1, x0:x1] = 0
            Image.fromarray(v).save(p)
            log.write(json.dumps({"id": recs[k]["id"], "boxes": [list(map(int, b)) for b in bl]}) + "\n")
            n += 1
    print(f"  overlay mask: {n} of {len(recs)} frames")


if __name__ == "__main__":
    main()
