# SPDX-License-Identifier: MIT-0
"""Sanity-check injector recorder dumps (REFRAKT_RECORD / refrakt inject --record).

    python3 check_depth.py SESSION_DIR [--png OUT_DIR] [--max N]

Per frame: source depth format and sample count, raw z range / median / share at the
clear value, and colour/depth edge alignment: the correlation of depth edges (on
inverse depth) with colour edges at offset 0 compared with the best offset within
+-6 px. An engine depth buffer that belongs to the presented frame peaks at 0
(|best| <= 1 px); a wrong buffer (shadow map, previous frame, UI) does not, and a
broken MSAA resolve shows up as a flat or noisy depth. Exit 1 if any frame fails.
--png writes colour | depth previews (needs Pillow).
"""
import argparse
import json
import os
import sys

import numpy as np

BYTES = {44: 4, 50: 4, 37: 4, 43: 4, 64: 4, 97: 8}  # B8G8R8A8/R8G8B8A8 (UNORM/SRGB), A2B10G10R10, RGBA16F


def load_color(path, w, h, fmt):
    raw = np.fromfile(path, dtype=np.uint8)
    if fmt == 97:
        img = raw.view(np.float16).reshape(h, w, 4).astype(np.float32)[..., :3]
        return np.clip(img, 0, 1)
    if fmt == 64:
        v = raw.view(np.uint32).reshape(h, w)
        return np.stack([(v >> s) & 1023 for s in (0, 10, 20)], -1).astype(np.float32) / 1023.0
    img = raw.reshape(h, w, 4)[..., :3].astype(np.float32) / 255.0
    return img[..., ::-1] if fmt in (44, 50) else img  # BGRA -> RGB


def edges(a):
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, 1:-1] = a[:, 2:] - a[:, :-2]
    gy[1:-1, :] = a[2:, :] - a[:-2, :]
    return np.hypot(gx, gy)


def alignment(color, inv, r=6):
    """(score at 0, best offset (dx, dy), best score): normalised correlation of edge maps."""
    luma = color @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    ec, ed = edges(luma), edges(inv)
    ec = ec - ec.mean()
    ed = ed - ed.mean()
    h, w = ec.shape
    c = ec[r:h - r, r:w - r]
    nc = np.linalg.norm(c) + 1e-9
    best, bo, s0 = -2.0, (0, 0), 0.0
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            d = ed[r + dy:h - r + dy, r + dx:w - r + dx]
            s = float((c * d).sum() / (nc * (np.linalg.norm(d) + 1e-9)))
            if dx == 0 and dy == 0:
                s0 = s
            if s > best:
                best, bo = s, (dx, dy)
    return s0, bo, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--png")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0, help="check only N evenly spaced frames")
    a = ap.parse_args()
    frames = [json.loads(l) for l in open(os.path.join(a.session, "frames.jsonl")) if l.strip()]
    if a.sample and len(frames) > a.sample:
        frames = [frames[i * len(frames) // a.sample] for i in range(a.sample)]
    if a.max:
        frames = frames[: a.max]
    bad = 0
    for f in frames:
        c, d = f["color"], f["depth"]
        if not os.path.exists(os.path.join(a.session, d["file"])):
            print(f"f{f['frame']:06d} missing (already ingested?)")
            continue
        color = load_color(os.path.join(a.session, c["file"]), c["w"], c["h"], c["format"])
        z = np.fromfile(os.path.join(a.session, d["file"]), dtype=np.float32).reshape(d["h"], d["w"])
        rev = bool(f.get("layer_reversed_z"))
        clear = 0.0 if rev else 1.0
        at_clear = float((z == clear).mean())
        disp = z if rev else 1.0 - z
        lo, hi = np.percentile(disp, [1, 99])
        inv = np.clip((disp - lo) / max(hi - lo, 1e-9), 0, 1).astype(np.float32)
        if inv.shape != color.shape[:2]:  # depth at another size than the swapchain: nearest resize
            yi = (np.arange(color.shape[0]) * inv.shape[0] // color.shape[0])
            xi = (np.arange(color.shape[1]) * inv.shape[1] // color.shape[1])
            inv = inv[yi][:, xi]
        s0, off, best = alignment(color, inv)
        flat = float(np.ptp(z)) < 1e-6
        ok = not flat and at_clear < 0.98 and abs(off[0]) <= 1 and abs(off[1]) <= 1 and s0 > 0.05
        bad += not ok
        print(f"f{f['frame']:06d} src_fmt {d.get('src_format')} x{d.get('samples', 1)} "
              f"{d['w']}x{d['h']} render {d.get('render_w')}x{d.get('render_h')} draws {d.get('draws')} "
              f"{'rev' if rev else 'std'}Z z {z.min():.5f}..{z.max():.5f} med {np.median(z):.5f} "
              f"clear {at_clear:.1%} edge r0 {s0:.3f} best {best:.3f}@{off} {'OK' if ok else 'FAIL'}")
        if a.png:
            from PIL import Image
            os.makedirs(a.png, exist_ok=True)
            dv = (np.stack([inv] * 3, -1) * 255).astype(np.uint8)
            cv = (np.clip(color, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(np.concatenate([cv, dv], 1)).resize((1280, 360)).save(
                os.path.join(a.png, f"f{f['frame']:06d}.png"))
    print(f"{len(frames) - bad}/{len(frames)} frames OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
