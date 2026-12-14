# SPDX-License-Identifier: MIT-0
"""Detect 2-D screen overlays in captured frames: flat white axis-aligned windows (e.g. an HTML panel showing a
"404" page that some maps / addons open on screen). They have no depth, so such frames are bad.

    python overlay_qc.py DATASET [MAP_SUBSTRING]   -> prints hit ids, writes DATASET/overlay_hits.json
"""
import json
import os
import sys

import numpy as np
from PIL import Image


def has_panel(png, min_w=0.12, min_h=0.12, tol=3):
    """A rectangle of near-pure white (>= 248 in R, G, B) at least min_w x min_h of the frame whose rows all
    share the same left/right edge (+- tol px at half resolution)."""
    im = np.asarray(Image.open(png).convert("RGB").reduce(2), dtype=np.uint8)
    h, w, _ = im.shape
    m = (im >= 248).all(-1)
    rows = np.where(m.sum(1) >= min_w * w)[0]
    if len(rows) < min_h * h:
        return False
    # longest run per row: start and length
    best = {}
    for y in rows:
        r = m[y].astype(np.int8)
        d = np.diff(np.concatenate([[0], r, [0]]))
        st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        i = int(np.argmax(en - st))
        if en[i] - st[i] >= min_w * w:
            best[y] = (st[i], en[i])
    # consecutive rows with the same edges
    run, prev = 0, None
    for y in range(h):
        e = best.get(y)
        if e and prev and abs(e[0] - prev[0]) <= tol and abs(e[1] - prev[1]) <= tol:
            run += 1
            if run >= min_h * h:
                return True
        else:
            run = 1 if e else 0
        prev = e
    return False


if __name__ == "__main__":
    ds = sys.argv[1]
    sub = sys.argv[2] if len(sys.argv) > 2 else ""
    hits = []
    for l in open(os.path.join(ds, "meta.jsonl")):
        r = json.loads(l)
        p = os.path.join(ds, r["id"] + ".png")
        if sub in r["id"] and os.path.exists(p) and has_panel(p):
            hits.append(r["id"])
            print(r["id"], flush=True)
    json.dump(hits, open(os.path.join(ds, "overlay_hits.json"), "w"))
    print("overlay frames:", len(hits))
