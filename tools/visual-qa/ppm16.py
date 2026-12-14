# SPDX-License-Identifier: MIT-0
"""Convert the gamescope hook's 16-bit PPM dumps (REFRAKT_GS_DUMP) to 8-bit PNG.
usage: ppm16.py IN.ppm OUT.png"""
import sys

import numpy as np
from PIL import Image


def read_ppm16(path):
    with open(path, "rb") as f:
        data = f.read()
    tok, pos = [], 0
    while len(tok) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        start = pos
        while not data[pos:pos + 1].isspace():
            pos += 1
        tok.append(data[start:pos])
    pos += 1
    w, h, mx = int(tok[1]), int(tok[2]), int(tok[3])
    dt = ">u2" if mx > 255 else "u1"
    a = np.frombuffer(data, dt, count=w * h * 3, offset=pos).reshape(h, w, 3)
    return a.astype(np.float32) / mx


if __name__ == "__main__":
    img = read_ppm16(sys.argv[1])
    Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(sys.argv[2])
