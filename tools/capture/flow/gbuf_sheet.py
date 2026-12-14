# SPDX-License-Identifier: MIT-0
"""Contact sheet of a decoded G-buffer frame (sanity check): colour | normal | albedo | roughness |
metallic | inverse depth.

    gbuf_sheet.py DATASET_DIR OUT.png [--id ID] [--n 3]
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw


def load(d, i, suffix):
    p = os.path.join(d, i + suffix)
    if not os.path.exists(p):
        return None
    if p.endswith(".npy"):
        return np.load(p).astype(np.float32)
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0


def tile(a, w, h):
    if a is None:
        return Image.new("RGB", (w, h))
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, -1)
    a = np.clip(np.nan_to_num(a), 0, 1)
    return Image.fromarray((a * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--id")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    meta = [json.loads(l) for l in open(os.path.join(a.dataset, "meta.jsonl"))]
    ids = [a.id] if a.id else [m["id"] for m in meta[:: max(1, len(meta) // a.n)][: a.n]]
    w, h = 480, 270
    cols = ["colour", "normal", "albedo", "roughness", "metallic", "inv depth"]
    sheet = Image.new("RGB", (w * len(cols), (h + 18) * len(ids) + 18), (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    for c, name in enumerate(cols):
        dr.text((c * w + 4, 2), name, fill=(255, 255, 255))
    for r, i in enumerate(ids):
        n = load(a.dataset, i, "_normal.npy")
        inv = load(a.dataset, i, "_invdepth.npy")
        if inv is not None:
            inv = inv / max(np.percentile(inv, 99), 1e-6)
        ims = [load(a.dataset, i, ".png"), None if n is None else n * 0.5 + 0.5, load(a.dataset, i, "_albedo.png"),
               load(a.dataset, i, "_rough.png"), load(a.dataset, i, "_metal.png"), inv]
        y = 18 + r * (h + 18)
        for c, im in enumerate(ims):
            sheet.paste(tile(im, w, h), (c * w, y))
        dr.text((4, y + h + 2), i, fill=(200, 200, 200))
    sheet.save(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
