# SPDX-License-Identifier: MIT-0
"""Builds the offline upscaler test set (docs/upscale.md) from native 1080p dataset frames.

    make_data.py [--out ~/.cache/refrakt/upscale-eval/data]

Per sequence `<out>/<seq>/`:
  ref/NNNN.png            native frame (the reference) with a static HUD drawn at native res
  in_x1.5/NNNN.png        the game's render at 1/1.5 res: area-downscaled scene + HUD drawn at that res
  in_x2/NNNN.png          same at 1/2
  hud_x{s}/NNNN.png       HUD mask at render res (255 = HUD, dilated 1 px), what the hud_mask provider gives
  flow_x{s}/NNNN.npy      exact motion at render res, f16 HxWx2, current -> previous px (scene motion,
                          also under the HUD, like engine motion vectors); missing for real clips
  masks/hud.png           HUD pixels at native res (metric region)
  masks/trailNNNN.png     (fg sequences) pixels the foreground left within the last 6 frames (ghost region)
  meta.json
Sequences: static_* (no motion), pan_* (camera pan by whole native px per frame, so render-res samples
land on new sub-pixel phases, the only source of extra detail without jitter), fg_* (pan + a fast
foreground disc: disocclusion / ghosting), clip_* (a real GMod clip, stride 3 at 60 fps, no exact motion).
"""
import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DS = os.path.expanduser("~/.cache/refrakt/datasets")
FONT = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"
SCALES = (1.5, 2.0)
CROP = (1536, 864)          # native crop: /1.5 = 1024x576, /2 = 768x432

STILLS = {
    "fence": "cp2077/cp2077-heywood-wellsprings-01-003689.png",
    "street": "cp2077/cp2077-drive-watson-citycenter-00-000642.png",
    "foliage": "cp2077/cp2077-pacifica-westwind-01-003830.png",
    "kabuki": "cp2077/cp2077-watson-kabuki-02-002690.png",
    "anime": "gmod-anime/gmod-ph_abandoned_church__r0__023504__train-013724.png",
    "anime2": "gmod-anime/gmod-test-gm_mallparking__r1__034935__test-018587.png",
    "tf2": "tf2/tf_linux64-pl_upward-000626.png",
    "ggst": "ggst/ggst-sc05-001079.png",
}
# name, kind, still, frames, pan (native px / frame)
SEQS = [
    ("static_street", "static", "street", 6, (0, 0)),
    ("static_anime", "static", "anime2", 6, (0, 0)),
    ("pan_fence", "pan", "fence", 24, (1, 0)),
    ("pan_foliage", "pan", "foliage", 24, (2, 1)),
    ("pan_anime", "pan", "anime", 24, (1, 1)),
    ("pan_tf2", "pan", "tf2", 24, (3, 0)),
    ("pan_ggst", "pan", "ggst", 24, (1, 0)),
    ("fg_kabuki", "fg", "kabuki", 24, (1, 0)),
]
CLIP = ("gmod.exe-20261210-205900", 6)


def load(p):
    return np.asarray(Image.open(os.path.join(DS, p)).convert("RGB"))


def hud_layer(w, h, s):
    """RGBA HUD drawn at w x h for a native frame scale s (1 = native). Static, top of everything."""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    big = ImageFont.truetype(FONT, max(6, round(26 / s)))
    small = ImageFont.truetype(FONT, max(5, round(15 / s)))
    m = round(24 / s)

    def text(xy, t, f, fill=(255, 255, 255, 255)):
        d.text(xy, t, font=f, fill=fill, stroke_width=max(1, round(2 / s)), stroke_fill=(0, 0, 0, 230))
    text((m, h - m - round(70 / s)), "HP 100   ARMOR 75", big)
    text((m, h - m - round(34 / s)), "AMMO 30 / 120", big, (255, 220, 120, 255))
    text((w - m - round(250 / s), m), "FPS 144  12:34  PING 23", small)
    text((w - m - round(250 / s), m + round(22 / s)), "Objective: reach the gate", small, (180, 230, 255, 255))
    # health bar with a 1 px border
    x0, y0, bw, bh = m, h - m - round(100 / s), round(300 / s), round(14 / s)
    d.rectangle([x0, y0, x0 + bw, y0 + bh], outline=(255, 255, 255, 255), width=1)
    d.rectangle([x0 + 2, y0 + 2, x0 + 2 + int((bw - 4) * 0.72), y0 + bh - 2], fill=(220, 60, 60, 255))
    # thin crosshair
    cx, cy, r = w // 2, h // 2, round(10 / s)
    d.line([cx - r, cy, cx - 3, cy], fill=(0, 255, 0, 255), width=1)
    d.line([cx + 3, cy, cx + r, cy], fill=(0, 255, 0, 255), width=1)
    d.line([cx, cy - r, cx, cy - 3], fill=(0, 255, 0, 255), width=1)
    d.line([cx, cy + 3, cx, cy + r], fill=(0, 255, 0, 255), width=1)
    return np.asarray(im)


def over(rgb, rgba):
    a = rgba[..., 3:4].astype(np.float32) / 255
    return (rgb.astype(np.float32) * (1 - a) + rgba[..., :3].astype(np.float32) * a + 0.5).astype(np.uint8)


def down(img, s):
    h, w = img.shape[:2]
    return cv2.resize(img, (round(w / s), round(h / s)), interpolation=cv2.INTER_AREA)


def save(p, a):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    Image.fromarray(a).save(p, compress_level=1)


def crop_size(img):
    h, w = img.shape[:2]
    cw, ch = CROP
    if w < cw + 96 or h < ch + 48:     # ggst is 1152x648: leave room for the pan, divisible by 6
        cw, ch = (w - 72) // 6 * 6, (h - 48) // 6 * 6
    return cw, ch


def write_frame(out, i, scene, hud_cache, flow_native=None, cut=None):
    """scene: native HxWx3 without HUD. flow_native: HxWx2 cur->prev native px or None."""
    h, w = scene.shape[:2]
    key = (w, h)
    if key not in hud_cache:
        # render-res HUD = the native HUD area-downscaled (premultiplied), so the layout matches the
        # reference exactly and HUD errors measure the upscaler, not different glyph hinting
        native = hud_layer(w, h, 1.0).astype(np.float32)
        pre = np.concatenate([native[..., :3] * native[..., 3:] / 255, native[..., 3:]], -1)
        hud_cache[key] = {1.0: native.astype(np.uint8)}
        for s in SCALES:
            d = cv2.resize(pre, (round(w / s), round(h / s)), interpolation=cv2.INTER_AREA)
            a = d[..., 3:]
            rgb = np.where(a > 0, d[..., :3] * 255 / np.maximum(a, 1e-3), 0)
            hud_cache[key][s] = np.concatenate([rgb, a], -1).clip(0, 255).round().astype(np.uint8)
    huds = hud_cache[key]
    save(f"{out}/ref/{i:04d}.png", over(scene, huds[1.0]))
    for s in SCALES:
        lo = down(scene, s)
        save(f"{out}/in_x{s:g}/{i:04d}.png", over(lo, huds[s]))
        m = (huds[s][..., 3] > 8).astype(np.uint8) * 255
        save(f"{out}/hud_x{s:g}/{i:04d}.png", cv2.dilate(m, np.ones((3, 3), np.uint8)))
        if flow_native is not None:
            fl = cv2.resize(flow_native, (lo.shape[1], lo.shape[0]), interpolation=cv2.INTER_NEAREST) / s
            os.makedirs(f"{out}/flow_x{s:g}", exist_ok=True)
            np.save(f"{out}/flow_x{s:g}/{i:04d}.npy", fl.astype(np.float16))
    if i == 0:
        save(f"{out}/masks/hud.png", (huds[1.0][..., 3] > 0).astype(np.uint8) * 255)


def disc_mask(w, h, c, r):
    yy, xx = np.mgrid[0:h, 0:w]
    return ((xx - c[0]) ** 2 + (yy - c[1]) ** 2) <= r * r


def make_seq(out, kind, still, n, pan):
    img = load(STILLS[still])
    cw, ch = crop_size(img)
    H, W = img.shape[:2]
    dx, dy = pan
    x0 = (W - cw - dx * (n - 1)) // 2
    y0 = (H - ch - dy * (n - 1)) // 2
    hud = {}
    fgtex, centers = None, []
    if kind == "fg":
        g = load(STILLS["ggst"])
        gy, gx = g.shape[0] // 2, g.shape[1] // 2      # a 400x400 centre square: characters, lines
        fgtex = cv2.resize(g[gy - 200:gy + 200, gx - 200:gx + 200], (240, 240), interpolation=cv2.INTER_AREA)
        r = 110
        centers = [(int(cw * 0.78) - 9 * t, int(ch * 0.30) + 4 * t) for t in range(n)]
    hist = []
    for t in range(n):
        sx, sy = x0 + dx * t, y0 + dy * t
        scene = img[sy:sy + ch, sx:sx + cw].copy()
        flow = np.zeros((ch, cw, 2), np.float32)
        flow[..., 0], flow[..., 1] = dx, dy
        if kind == "fg":
            c = centers[t]
            m = disc_mask(cw, ch, c, r)
            ys, xs = np.nonzero(m)
            scene[ys, xs] = fgtex[ys - (c[1] - 120), xs - (c[0] - 120)]
            if t > 0:
                pc = centers[t - 1]
                flow[m, 0], flow[m, 1] = pc[0] - c[0], pc[1] - c[1]
            trail = np.zeros((ch, cw), bool)
            for pc in hist[-6:]:
                trail |= disc_mask(cw, ch, pc, r)
            trail &= ~m
            save(f"{out}/masks/trail{t:04d}.png", trail.astype(np.uint8) * 255)
            hist.append(c)
        write_frame(out, t, scene, hud, flow if kind != "static" else np.zeros((ch, cw, 2), np.float32))
    return dict(kind=kind, still=STILLS[still], frames=n, pan=pan, crop=[cw, ch], fg_centers=centers)


def make_clip(out):
    meta = [json.loads(l) for l in open(os.path.join(DS, "gmod-clips", "meta.jsonl"))]
    rows = sorted((r for r in meta if (r["session"], r["clip"]) == CLIP), key=lambda r: r["src_frame"])
    hud = {}
    cw, ch = CROP
    for t, r in enumerate(rows):
        img = load(f"gmod-clips/{r['id']}.png")
        H, W = img.shape[:2]
        y0, x0 = (H - ch) // 2, (W - cw) // 2
        write_frame(out, t, img[y0:y0 + ch, x0:x0 + cw].copy(), hud, None)
    return dict(kind="clip", frames=len(rows), ids=[r["id"] for r in rows], crop=[cw, ch],
                note="stride 3 at 60 fps (20 fps effective), no exact motion between samples")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/refrakt/upscale-eval/data"))
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    for name, kind, still, n, pan in SEQS:
        if a.only and a.only not in name:
            continue
        out = os.path.join(a.out, name)
        m = make_seq(out, kind, still, n, pan)
        json.dump(dict(m, name=name, scales=SCALES), open(f"{out}/meta.json", "w"), indent=1)
        print(name, m["crop"], n)
    if not a.only or "clip" in a.only:
        out = os.path.join(a.out, "clip_gmod")
        m = make_clip(out)
        json.dump(dict(m, name="clip_gmod", scales=SCALES), open(f"{out}/meta.json", "w"), indent=1)
        print("clip_gmod", m["frames"])


if __name__ == "__main__":
    main()
