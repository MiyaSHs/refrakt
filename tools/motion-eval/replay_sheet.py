# SPDX-License-Identifier: MIT-0
"""Before/after sheet of gamescope-hook dumps (hook_replay.sh runs): one row per run, columns =
full frame before | after, and a 2x crop around the region the chain changed most.

    replay_sheet.py OUT.png RUN_DIR [RUN_DIR ...]
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw


def ppm(p):
    with open(p, "rb") as f:
        data = f.read()
    parts, i = [], 0
    while len(parts) < 4:  # P6 W H MAX, skipping comments
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            i = data.index(b"\n", i) + 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        parts.append(data[i:j])
        i = j
    i += 1
    w, h, mx = int(parts[1]), int(parts[2]), int(parts[3])
    dt = ">u2" if mx > 255 else "u1"
    a = np.frombuffer(data, dt, count=w * h * 3, offset=i).reshape(h, w, 3).astype(np.float32) / mx
    return a


def img(a, w, h):
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    W, H, C = 640, 360, 360
    sheet = Image.new("RGB", (2 * W + 2 * C, len(runs) * (H + 20) + 20), (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    for k, t in enumerate(["before (hook input)", "after", "crop before (2x)", "crop after (2x)"]):
        dr.text(([0, W, 2 * W, 2 * W + C][k] + 4, 4), t, fill=(255, 255, 255))
    for r, d in enumerate(runs):
        b = ppm(os.path.join(d, "dump", "before.ppm"))
        a = ppm(os.path.join(d, "dump", "after.ppm"))
        y = 20 + r * (H + 20)
        sheet.paste(img(b, W, H), (0, y))
        sheet.paste(img(a, W, H), (W, y))
        diff = np.abs(a - b).mean(-1)
        hh, ww = diff.shape
        cs = min(hh, ww) // 6
        best, by, bx = -1, 0, 0
        for yy in range(0, hh - cs, cs // 2):
            for xx in range(0, ww - cs, cs // 2):
                v = diff[yy:yy + cs, xx:xx + cs].mean()
                if v > best:
                    best, by, bx = v, yy, xx
        sheet.paste(img(b[by:by + cs, bx:bx + cs], C, H), (2 * W, y))
        sheet.paste(img(a[by:by + cs, bx:bx + cs], C, H), (2 * W + C, y))
        dr.text((4, y + H + 3), f"{os.path.basename(d.rstrip('/'))}  mean |after-before| {diff.mean():.4f}",
                fill=(220, 220, 220))
    sheet.save(out)
    print(out)


if __name__ == "__main__":
    main()
