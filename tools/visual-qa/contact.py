# SPDX-License-Identifier: MIT-0
"""Before/after contact sheet from two posthook_set.sh output dirs.

Rows = frames; per view (ini name) two columns: before | after, optionally a crop.
usage: contact.py BEFORE_DIR AFTER_DIR OUT.jpg VIEW[,VIEW...] [--crop x0,y0,x1,y1] [--width 640]
       [--labels "before,after"]
"""
import argparse
import os

from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("out")
    ap.add_argument("views")
    ap.add_argument("--crop")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--labels", default="before,after")
    a = ap.parse_args()
    views = a.views.split(",")
    lb, la = a.labels.split(",")
    frames = sorted(f for f in os.listdir(os.path.join(a.after, views[0])) if f.endswith(".png"))
    crop = tuple(int(v) for v in a.crop.split(",")) if a.crop else None
    tiles = []
    for f in frames:
        row = []
        for v in views:
            for d, lab in ((a.before, lb), (a.after, la)):
                p = os.path.join(d, v, f)
                im = Image.open(p).convert("RGB") if os.path.exists(p) else Image.new("RGB", (1920, 1080), (40, 0, 0))
                if crop:
                    im = im.crop(crop)
                h = int(im.height * a.width / im.width)
                im = im.resize((a.width, h), Image.LANCZOS)
                ImageDraw.Draw(im).text((6, 4), f"{v} {lab}  {f[:40]}", fill=(255, 255, 0))
                row.append(im)
        tiles.append(row)
    th = max(t.height for r in tiles for t in r)
    sheet = Image.new("RGB", (a.width * len(tiles[0]) + 4 * (len(tiles[0]) - 1), (th + 4) * len(tiles)), (20, 20, 20))
    for y, r in enumerate(tiles):
        for x, t in enumerate(r):
            sheet.paste(t, (x * (a.width + 4), y * (th + 4)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sheet.save(a.out, quality=90)
    print(a.out, sheet.size)


if __name__ == "__main__":
    main()
