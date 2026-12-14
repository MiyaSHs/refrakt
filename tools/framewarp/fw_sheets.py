# SPDX-License-Identifier: MIT-0
"""Contact sheets from Frame Warp dumps (fork: framewarp-dump.on during a self-test).

Each dump dir holds framewarp-dump-shown.bmp (the game's frame), -warped.bmp (Latewarp's output for the same frame),
-cover.bmp (HUD alpha) and -depth.bin (float32). For every dump: a full pair with a difference map, and 2x crops of
the strongest depth edges (where the turn uncovers background: the inpainter's work), the HUD and the gun.

usage: fw_sheets.py <frames dir> <out dir> [label]
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

C = 200  # crop size before 2x


def load(d: Path, name: str):
    p = d / f"framewarp-dump-{name}.bmp"
    return np.asarray(Image.open(p).convert("RGB")) if p.exists() else None


def depth_edges(d: Path, w: int, h: int, n: int = 3):
    p = d / "framewarp-dump-depth.bin"
    if not p.exists():
        return []
    z = np.fromfile(p, dtype=np.float32)
    if z.size < w * h:
        return []
    z = z[: w * h].reshape(h, w)
    z = np.where(np.isfinite(z), z, 0)
    g = np.abs(np.diff(z, axis=1, prepend=z[:, :1])) + np.abs(np.diff(z, axis=0, prepend=z[:1]))
    # (Not the bottom-right third, where the gun is; that gets its own crop.)
    g[int(h * 0.55):, int(w * 0.55):] = 0
    g[:C // 2], g[-C // 2:], g[:, :C // 2], g[:, -C // 2:] = 0, 0, 0, 0
    out = []
    for _ in range(n):
        y, x = np.unravel_index(np.argmax(g), g.shape)
        if g[y, x] <= 0:
            break
        out.append(("edge", int(x), int(y)))
        g[max(0, y - C):y + C, max(0, x - C):x + C] = 0
    return out


def hud_spot(cover):
    if cover is None:
        return None
    a = cover[..., 0].astype(np.float32)
    if a.max() < 16:
        return None
    k = C
    best, at = -1.0, None
    for y in range(0, a.shape[0] - k, k // 2):
        for x in range(0, a.shape[1] - k, k // 2):
            s = a[y:y + k, x:x + k].mean()
            if s > best:
                best, at = s, (x + k // 2, y + k // 2)
    return ("hud", *at)


def crop(img, x, y):
    h, w = img.shape[:2]
    x0, y0 = min(max(0, x - C // 2), w - C), min(max(0, y - C // 2), h - C)
    return Image.fromarray(img[y0:y0 + C, x0:x0 + C]).resize((2 * C, 2 * C), Image.NEAREST)


def sheet(d: Path, out: Path, label: str):
    shown, warped, cover = load(d, "shown"), load(d, "warped"), load(d, "cover")
    if shown is None or warped is None:
        return None
    h, w = shown.shape[:2]
    diff = np.clip(np.abs(shown.astype(np.int16) - warped.astype(np.int16)).sum(-1) * 2, 0, 255).astype(np.uint8)
    half = (w // 2, h // 2)
    top = Image.new("RGB", (half[0] * 3, half[1] + 20), "black")
    for i, (im, t) in enumerate([(shown, "game frame (warp off)"), (warped, "Latewarp output (warp on)"), (np.stack([diff] * 3, -1), "difference x2")]):
        top.paste(Image.fromarray(im).resize(half, Image.BILINEAR), (i * half[0], 20))
        ImageDraw.Draw(top).text((i * half[0] + 4, 4), t, fill="white")
    spots = depth_edges(d, w, h) + [s for s in [hud_spot(cover), ("gun", int(w * 0.72), int(h * 0.78))] if s]
    row = Image.new("RGB", (len(spots) * (4 * C + 8), 2 * C + 20), "black")
    for i, (kind, x, y) in enumerate(spots):
        ox = i * (4 * C + 8)
        row.paste(crop(shown, x, y), (ox, 20))
        row.paste(crop(warped, x, y), (ox + 2 * C, 20))
        ImageDraw.Draw(row).text((ox + 4, 4), f"{kind} @{x},{y}: off | on (2x)", fill="white")
    img = Image.new("RGB", (max(top.width, row.width), top.height + row.height + 24), "black")
    ImageDraw.Draw(img).text((4, 4), f"{label} {d.name}", fill="yellow")
    img.paste(top, (0, 24))
    img.paste(row, (0, 24 + top.height))
    p = out / f"{label}-{d.name}-sheet.png"
    img.save(p)
    return p


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    label = sys.argv[3] if len(sys.argv) > 3 else "framewarp"
    out.mkdir(parents=True, exist_ok=True)
    for d in sorted(p for p in src.iterdir() if p.is_dir()):
        r = sheet(d, out, label)
        print(d.name, "->", r if r else "no shown/warped pair")


if __name__ == "__main__":
    main()
