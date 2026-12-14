# SPDX-License-Identifier: MIT-0
"""Synthetic HUD clip with a ground-truth alpha mask (HUD mask evaluation).

A HUD-free game frame is panned / zoomed (camera motion, with still segments)
and a game-like HUD is alpha-composited on top: anti-aliased text with a soft
drop shadow, a semi-transparent panel, a minimap ring, a thin crosshair, small
objective text, and a bar whose fill changes (dynamic element). A blown-out
white band is pasted into the scene (bright, flat, static-looking interior:
false-positive bait).

usage: hud_synth.py BACKGROUND.png OUTDIR [--seconds 12] [--fps 60]
Writes OUTDIR/clip.mkv (FFV1 RGB, lossless), OUTDIR/alpha.png (GT alpha of the
static HUD, 8 bit), OUTDIR/alpha_dyn.png (the dynamic bar's area: excluded from
the scores), OUTDIR/hud_rgba.png, OUTDIR/frame_*.png (a few composited frames).
"""
import argparse
import math
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1920, 1080
SS = 4  # supersampling of the HUD layer (anti-aliased edges)
BOLD = "/usr/share/fonts/noto/NotoSans-Bold.ttf"
REG = "/usr/share/fonts/noto/NotoSans-Regular.ttf"


def hud_layer():
    """Static HUD as premultiplied-free RGBA float (H, W, 4), alpha in [0, 1]."""
    big = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    s = SS
    f_big = ImageFont.truetype(BOLD, 56 * s)
    f_mid = ImageFont.truetype(BOLD, 34 * s)
    f_small = ImageFont.truetype(REG, 15 * s)
    # semi-transparent panel behind the ammo counter (bottom right)
    d.rounded_rectangle([1600 * s, 940 * s, 1880 * s, 1040 * s], radius=14 * s, fill=(10, 14, 20, 115))
    d.text((1625 * s, 952 * s), "30 / 120", font=f_big, fill=(235, 240, 245, 255))
    # minimap ring (top right): translucent disc + opaque outline
    d.ellipse([1650 * s, 40 * s, 1870 * s, 260 * s], fill=(20, 30, 40, 150), outline=(230, 230, 230, 255), width=3 * s)
    d.polygon([(1760 * s, 130 * s), (1748 * s, 165 * s), (1772 * s, 165 * s)], fill=(255, 210, 40, 255))
    # crosshair: thin lines, 2 px, gap in the middle
    for x0, y0, x1, y1 in [(940, 539, 952, 541), (968, 539, 980, 541), (959, 520, 961, 532), (959, 548, 961, 560)]:
        d.rectangle([x0 * s, y0 * s, x1 * s, y1 * s], fill=(255, 255, 255, 230))
    # objective text, small (top left), 1 px rule under it
    d.text((40 * s, 36 * s), "OBJECTIVE: Reach the rooftop (0/1)", font=f_small, fill=(240, 240, 240, 255))
    d.rectangle([40 * s, 60 * s, 330 * s, 60 * s + s - 1], fill=(240, 200, 60, 255))
    small = big.resize((W, H), Image.LANCZOS)
    # health text with a soft drop shadow (bottom left)
    txt = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    ImageDraw.Draw(txt).text((60 * s, 960 * s), "HEALTH 100", font=f_mid, fill=(255, 255, 255, 255))
    txt = txt.resize((W, H), Image.LANCZOS)
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sa = np.asarray(txt)[..., 3].astype(np.float32)
    sha = Image.fromarray(np.roll(np.roll(sa, 3, 0), 3, 1).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))
    sh.putalpha(Image.fromarray((np.asarray(sha).astype(np.float32) * 0.8).astype(np.uint8)))
    out = Image.alpha_composite(Image.alpha_composite(small, sh), txt)
    return np.asarray(out).astype(np.float32) / 255.0


def bar_layer(t):
    """Dynamic element: a stamina bar whose fill moves (alpha (H, W), rgb)."""
    a = np.zeros((H, W), np.float32)
    rgb = np.zeros((H, W, 3), np.float32)
    x0, y0, x1, y1 = 60, 1020, 360, 1032
    fill = int(x0 + (x1 - x0) * (0.5 + 0.5 * math.sin(t * 1.3)))
    a[y0:y1, x0:x1] = 0.35
    rgb[y0:y1, x0:x1] = (0.1, 0.1, 0.1)
    a[y0:y1, x0:fill] = 0.95
    rgb[y0:y1, x0:fill] = (0.3, 0.9, 0.4)
    return a, rgb, (x0, y0, x1, y1)


def camera(t, T):
    """Camera path: pan + zoom with two still segments. Returns (cx, cy, zoom)."""
    u = t / T
    still = (0.30 < u < 0.38) or (0.70 < u < 0.76)
    tt = t
    if u >= 0.38:
        tt -= 0.08 * T
    if u >= 0.76:
        tt -= 0.06 * T
    if 0.30 < u < 0.38:
        tt = 0.30 * T
    if 0.70 < u < 0.76:
        tt = 0.70 * T - 0.08 * T
    cx = 0.5 + 0.09 * math.sin(tt * 0.7) + 0.03 * math.sin(tt * 2.3)
    cy = 0.5 + 0.06 * math.sin(tt * 0.5 + 1.0)
    z = 1.0 + 0.08 * (0.5 + 0.5 * math.sin(tt * 0.31))
    return cx, cy, z, still


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("background")
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--fps", type=int, default=60)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bg = Image.open(a.background).convert("RGB").resize((W, H), Image.LANCZOS)
    bgn = np.asarray(bg).astype(np.float32) / 255.0
    # blown-out band (bright, flat): false-positive bait
    yy = np.linspace(0, 1, 110)[:, None, None]
    bgn[330:440, 500:1400] = np.clip(0.97 + 0.03 * yy, 0, 1)
    src = Image.fromarray((bgn * 255 + 0.5).astype(np.uint8))
    scale = 1.35
    bigbg = src.resize((int(W * scale), int(H * scale)), Image.LANCZOS)
    BW, BH = bigbg.size
    hud = hud_layer()
    ha, hrgb = hud[..., 3:4], hud[..., :3]
    Image.fromarray((hud * 255 + 0.5).astype(np.uint8), "RGBA").save(os.path.join(a.out, "hud_rgba.png"))
    Image.fromarray((ha[..., 0] * 255 + 0.5).astype(np.uint8)).save(os.path.join(a.out, "alpha.png"))
    _, _, (x0, y0, x1, y1) = bar_layer(0)
    dyn = np.zeros((H, W), np.uint8)
    dyn[y0 - 2:y1 + 2, x0 - 2:x1 + 2] = 255
    Image.fromarray(dyn).save(os.path.join(a.out, "alpha_dyn.png"))
    n = int(a.seconds * a.fps)
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-", "-c:v", "ffv1", "-pix_fmt", "gbrp",
                           os.path.join(a.out, "clip.mkv")], stdin=subprocess.PIPE)
    still_frames = []
    for i in range(n):
        t = i / a.fps
        cx, cy, z, still = camera(t, a.seconds)
        cw, ch = BW / scale / z, BH / scale / z
        left = min(max(cx * BW - cw / 2, 0), BW - cw)
        top = min(max(cy * BH - ch / 2, 0), BH - ch)
        frame = bigbg.transform((W, H), Image.EXTENT, (left, top, left + cw, top + ch), Image.BILINEAR)
        s = np.asarray(frame).astype(np.float32) / 255.0
        f = hrgb * ha + s * (1 - ha)
        ba, brgb, _ = bar_layer(t)
        f = brgb * ba[..., None] + f * (1 - ba[..., None])
        out = (np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8)
        ff.stdin.write(out.tobytes())
        if still:
            still_frames.append(i)
        if i in (0, n // 4, n // 2):
            Image.fromarray(out).save(os.path.join(a.out, f"frame_{i:04d}.png"))
            Image.fromarray((s * 255 + 0.5).astype(np.uint8)).save(os.path.join(a.out, f"clean_{i:04d}.png"))
    ff.stdin.close()
    ff.wait()
    print(f"{n} frames, still frames {len(still_frames)}, out {a.out}")


if __name__ == "__main__":
    main()
