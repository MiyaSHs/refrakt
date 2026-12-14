# SPDX-License-Identifier: MIT-0
"""Score an engine_jitter A/B run on a STATIC scene from REFRAKT_DUMP dumps tagged off_NN / on_NN / off2_NN
(source.png = game frame as rendered, processed.png = chain output, e.g. taa; motion.npy).

Reference: the mean of the jittered source frames (a supersampled image of the static scene: the Halton
samples cover each pixel's footprint). Per state, on edge pixels (top 10 % gradient of the reference):
  err_ref     mean |processed - reference| (8-bit levels): how close the output gets to the supersampled
              image (no jitter: TAA cannot recover sub-pixel detail, aliasing stays)
  detail      mean |laplacian(processed)| / mean |laplacian(reference)|
  shimmer     mean |processed_i - processed_i+1| (temporal flicker of the output; shimmer_in = same for source)
  wobble      global shift (px) of each processed frame against the first of its state (phase correlation,
              sub-pixel peak fit): max and mean |shift| -> visible jitter wobble; wobble_in = same for source
  hud         share of non-binary pixels inside the Lua barcode (2D overlay, drawn without depth test):
              0 = HUD not jittered (its edges stay crisp)
  motion      mean |motion| px (static camera: the unjittered motion must be ~0)

    jitter_ab.py DUMP_DIR [--crop x,y,w,h --sheet OUT.png]
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage


def img(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float64)


def shift(a, b):
    """sub-pixel translation of b relative to a (grey images), phase correlation + parabolic peak fit."""
    A, B = np.fft.fft2(a - a.mean()), np.fft.fft2(b - b.mean())
    r = A.conj() * B
    r /= np.abs(r) + 1e-9
    c = np.fft.ifft2(r).real
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    h, w = c.shape

    def fit(m, p, z):
        d = m - 2 * z + p
        return 0.0 if abs(d) < 1e-12 else 0.5 * (m - p) / d

    dy = fit(c[(iy - 1) % h, ix], c[(iy + 1) % h, ix], c[iy, ix])
    dx = fit(c[iy, (ix - 1) % w], c[iy, (ix + 1) % w], c[iy, ix])
    y, x = iy + dy, ix + dx
    if y > h / 2:
        y -= h
    if x > w / 2:
        x -= w
    return x, y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump")
    ap.add_argument("--crop", default="")
    ap.add_argument("--sheet", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    runs = {}
    for d in sorted(glob.glob(os.path.join(a.dump, "*_*"))):
        tag = os.path.basename(d).split("_", 1)[1]
        state = tag.rsplit("_", 1)[0]
        if os.path.exists(os.path.join(d, "processed.png")):
            runs.setdefault(state, []).append(d)
    print({k: len(v) for k, v in runs.items()})
    on_src = [img(os.path.join(d, "source.png")) for d in runs["on"]]
    ref = np.mean(on_src, 0)
    g = ref.mean(-1)
    grad = np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))
    edge = grad > np.percentile(grad, 90)
    edge[:40, :200] = False  # barcode
    lap = lambda x: np.abs(ndimage.laplace(x.mean(-1)))
    lref = lap(ref)[edge].mean()
    out = {}
    last = {}
    for state, ds in runs.items():
        P = [img(os.path.join(d, "processed.png")) for d in ds]
        Sx = [img(os.path.join(d, "source.png")) for d in ds]
        o = {"frames": len(ds)}
        o["err_ref"] = float(np.mean([np.abs(p - ref).mean(-1)[edge].mean() for p in P]))
        o["err_ref_source"] = float(np.mean([np.abs(s - ref).mean(-1)[edge].mean() for s in Sx]))
        o["detail"] = float(np.mean([lap(p)[edge].mean() for p in P]) / lref)
        o["shimmer"] = float(np.mean([np.abs(P[i] - P[i + 1]).mean(-1)[edge].mean() for i in range(len(P) - 1)]))
        o["shimmer_in"] = float(np.mean([np.abs(Sx[i] - Sx[i + 1]).mean(-1)[edge].mean() for i in range(len(Sx) - 1)]))
        cy, cx = P[0].shape[0] // 2, P[0].shape[1] // 2
        win = (slice(cy - 256, cy + 256), slice(cx - 256, cx + 256))
        sh = [shift(P[0].mean(-1)[win], p.mean(-1)[win]) for p in P[1:]]
        shi = [shift(Sx[0].mean(-1)[win], s.mean(-1)[win]) for s in Sx[1:]]
        o["wobble_max"] = float(max(np.hypot(*s) for s in sh))
        o["wobble_mean"] = float(np.mean([np.hypot(*s) for s in sh]))
        o["wobble_in_max"] = float(max(np.hypot(*s) for s in shi))
        bc = np.stack([s[2:8, 2:2 + 21 * 6].mean(-1) for s in Sx])
        o["hud_nonbinary"] = float(((bc > 24) & (bc < 231)).mean())
        mv = []
        for d in ds:
            f = os.path.join(d, "motion.npy")
            if os.path.exists(f):
                m = np.load(f).astype(np.float64)
                mv.append(np.hypot(m[..., 0], m[..., 1]).mean())
        o["motion_mean_px"] = float(np.mean(mv)) if mv else None
        out[state] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}
        print(state, json.dumps(out[state]))
        last[state] = P[-1]
        last[state + "_src"] = Sx[-1]
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    if a.sheet:
        h, w = ref.shape[:2]
        x, y, cw, ch = (int(v) for v in a.crop.split(",")) if a.crop else (w // 2 - 120, h // 2 - 68, 240, 136)
        cols = [("off_src", last.get("off_src")), ("off taa", last.get("off")), ("on src", last.get("on_src")),
                ("on taa", last.get("on")), ("reference", ref)]
        cols = [(n, c) for n, c in cols if c is not None]
        z = 3
        sheet = Image.new("RGB", (len(cols) * (cw * z + 6), ch * z), (30, 30, 30))
        for i, (_, c) in enumerate(cols):
            t = Image.fromarray(np.clip(c[y:y + ch, x:x + cw], 0, 255).astype(np.uint8)).resize((cw * z, ch * z),
                                                                                                Image.NEAREST)
            sheet.paste(t, (i * (cw * z + 6), 0))
        sheet.save(a.sheet)
        print("sheet:", a.sheet, " | ".join(n for n, _ in cols), f"crop {x},{y},{cw},{ch}")


if __name__ == "__main__":
    main()
