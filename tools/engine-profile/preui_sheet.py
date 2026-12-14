#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Before/after check of the injector pre-UI grab from REFRAKT_DUMP dumps (docs/engine-profiles.md).

Per dump with preui_* images (locked grab): F = preui_final.png (game frame with HUD), S = preui_pre.png
(snapshot before the UI), P = processed.png (effects on S, HUD composited back), A = preui_alpha.npy.

Metrics (8-bit levels):
  hud_px        pixels the UI touched (A > 0.03; the layer composites with A x 4)
  hud_change    mean / p99 / max |P - F| on UI pixels: 0 = HUD untouched by the effect
  effect_far    mean |P - F| on scene pixels 8-24 px away from the UI (how strong the effect is)
  effect_ring   mean |P - F| on scene pixels 1-3 px around the UI
  halo          effect_ring / effect_far: ~1 no halo; << 1 the effect stops short of the UI (dark/light rim)

  preui_sheet.py DUMP_DIR... [--out SHEET.png] [--crops N]
Writes a sheet: per dump the N largest UI regions as crops F | P | |P-F| x4 | UI mask, plus a summary.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def load(d):
    f = np.asarray(Image.open(os.path.join(d, "preui_final.png")).convert("RGB")).astype(np.float32)
    p = np.asarray(Image.open(os.path.join(d, "processed.png")).convert("RGB")).astype(np.float32)
    a = np.load(os.path.join(d, "preui_alpha.npy")).astype(np.float32)
    if a.ndim == 3:
        a = a[..., 0]
    return f, p, a


def metrics(f, p, a):
    ui = a > 0.03
    diff = np.abs(p - f).max(-1)
    dist = ndimage.distance_transform_edt(~ui)
    ring = (dist >= 1) & (dist <= 3)
    far = (dist >= 8) & (dist <= 24)
    m = {"hud_px": int(ui.sum()), "hud_share_pct": round(100.0 * ui.mean(), 3)}
    if ui.any():
        hd = diff[ui]
        m.update(hud_change_mean=round(float(hd.mean()), 3), hud_change_p99=round(float(np.percentile(hd, 99)), 2),
                 hud_change_max=round(float(hd.max()), 1))
        # opaque UI (gained alpha saturates): must be exactly the game's own pixels
        op = a > 0.25
        if op.any():
            m["hud_opaque_change_max"] = round(float(diff[op].max()), 1)
    if ring.any() and far.any():
        er, ef = float(diff[ring].mean()), float(diff[far].mean())
        m.update(effect_ring=round(er, 2), effect_far=round(ef, 2), halo=round(er / ef, 3) if ef > 0.5 else None)
    return m, ui, diff


def crops(ui, n, pad=24):
    lab, k = ndimage.label(ndimage.binary_dilation(ui, iterations=12))
    if not k:
        return []
    sizes = ndimage.sum(ui, lab, range(1, k + 1))
    out = []
    for i in np.argsort(-sizes)[:n]:
        sl = ndimage.find_objects((lab == i + 1).astype(np.int32))[0]
        y0, y1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, ui.shape[0])
        x0, x1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, ui.shape[1])
        out.append((y0, y1, x0, x1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--crops", type=int, default=3)
    ap.add_argument("--title", default="")
    args = ap.parse_args()
    rows, report = [], []
    for d in args.dumps:
        if not os.path.exists(os.path.join(d, "preui_alpha.npy")):
            continue
        f, p, a = load(d)
        m, ui, diff = metrics(f, p, a)
        m["dump"] = os.path.basename(os.path.normpath(d))
        report.append(m)
        for (y0, y1, x0, x1) in crops(ui, args.crops):
            tiles = [f[y0:y1, x0:x1], p[y0:y1, x0:x1], np.repeat(np.minimum(diff[y0:y1, x0:x1] * 4, 255)[..., None], 3, -1),
                     np.repeat((ui[y0:y1, x0:x1] * 255.0)[..., None], 3, -1)]
            scale = max(1, min(4, 360 // max(1, y1 - y0)))
            row = np.concatenate([np.pad(t, ((0, 0), (0, 6), (0, 0)), constant_values=40) for t in tiles], 1)
            im = Image.fromarray(row.clip(0, 255).astype(np.uint8))
            im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
            rows.append((m["dump"], (y0, x0), im))
    print(json.dumps(report, indent=1))
    if args.out and rows:
        w = min(max(r[2].width for r in rows), 2400)
        h = sum(min(r[2].height, 600) + 22 for r in rows) + 40
        sheet = Image.new("RGB", (w, h), (24, 24, 24))
        dr = ImageDraw.Draw(sheet)
        dr.text((6, 6), args.title + "   columns: game frame F | ours P (effect under HUD) | |P-F| x4 | UI mask", fill=(230, 230, 230))
        y = 40
        for name, (yy, xx), im in rows:
            dr.text((6, y), "%s  crop at y=%d x=%d" % (name, yy, xx), fill=(200, 200, 120))
            im = im.crop((0, 0, min(im.width, w), min(im.height, 600)))
            sheet.paste(im, (0, y + 16))
            y += im.height + 22
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        sheet.save(args.out)
        print("sheet:", args.out)


if __name__ == "__main__":
    sys.exit(main())
