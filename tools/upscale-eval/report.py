# SPDX-License-Identifier: MIT-0
"""Tables + comparison sheets from run_eval.py results (docs/upscale.md).

    report.py [--out ~/.cache/refrakt/upscale-eval/out] [--sheets $REFRAKT_QA_DIR/upscale]
Prints markdown: per content class and scale, every method's frame-mean metrics (see metrics.py),
then GPU timings from <out>/../timing/*.jsonl. Sheets: native | method crops (2x nearest).
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HOME = os.path.expanduser("~")
CLASSES = {
    "photo": ["static_street", "pan_fence", "pan_foliage", "fg_kabuki"],
    "stylized": ["pan_tf2"],
    "anime": ["static_anime", "pan_anime", "pan_ggst"],
    "clip": ["clip_gmod"],
}
COLS = [("psnr", "PSNR", "{:.2f}"), ("ssim", "SSIM", "{:.3f}"), ("lpips", "LPIPS", "{:.3f}"),
        ("sharp", "sharp", "{:.2f}"), ("ring", "ring", "{:.2f}"), ("hud_psnr", "HUD PSNR", "{:.2f}"),
        ("hud_sharp", "HUD sharp", "{:.2f}"), ("flicker", "flicker", "{:.2f}"), ("trail_x", "ghost x", "{:.2f}")]
FONT = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"
# (seq, scale, frame, x, y, w, h, title)
CROPS = [
    ("pan_fence", "2", 23, 560, 120, 256, 160, "fence bars, x2, pan 1 px/frame"),
    ("pan_fence", "1.5", 23, 0, 700, 320, 140, "HUD text, x1.5 (camera panning under it)"),
    ("pan_ggst", "2", 23, 330, 200, 256, 160, "Guilty Gear Strive (cel), x2"),
    ("pan_anime", "1.5", 12, 830, 300, 256, 200, "GMod anime model, x1.5"),
    ("fg_kabuki", "2", 12, 1000, 120, 320, 220, "fast foreground disc: trail behind it (ghosting), x2"),
    ("clip_gmod", "1.5", 20, 600, 300, 300, 200, "real GMod clip (20 fps, estimated motion), x1.5"),
    ("pan_foliage", "2", 23, 900, 150, 256, 160, "foliage + glass, x2"),
]


def load(out):
    return json.load(open(os.path.join(out, "results.json")))


def methods_of(res):
    seen = []
    for k in res:
        m = k.split("|")[2]
        if m not in seen:
            seen.append(m)
    return seen


def agg(res, seqs, scale, method):
    vals = {}
    for s in seqs:
        r = res.get(f"{s}|x{scale}|{method}")
        if not r:
            continue
        for k, v in r.items():
            vals.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in vals.items()}


def table(res, seqs, scale, methods):
    rows = ["| method | " + " | ".join(c[1] for c in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    for m in methods:
        a = agg(res, seqs, scale, m)
        if not a:
            continue
        cells = [c[2].format(a[c[0]]) if c[0] in a else "-" for c in COLS]
        rows.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def timings(out):
    d = os.path.join(os.path.dirname(out.rstrip("/")), "timing")
    lines = []
    p = os.path.join(d, "timing.jsonl")
    if os.path.exists(p):
        lines.append("| filter | 1440p -> 4K ms | 1080p -> 1440p ms | 1080p -> 4K ms |")
        lines.append("|---|---|---|---|")
        rows = [json.loads(l) for l in open(p) if l.strip()]
        for m in dict.fromkeys(r["method"] for r in rows):
            def ms(i, o):
                r = next((r for r in rows if r["method"] == m and r["in"] == i and r["out"] == o), None)
                return f"{r['ms_median']:.3f}" if r else "-"
            lines.append(f"| {m} | {ms('2560x1440', '3840x2160')} | {ms('1920x1080', '2560x1440')} | "
                         f"{ms('1920x1080', '3840x2160')} |")
    p = os.path.join(d, "anime4k.jsonl")
    if os.path.exists(p):
        lines.append("")
        lines.append("| Anime4K (libplacebo, rough) | output | extra ms / frame |")
        lines.append("|---|---|---|")
        for l in open(p):
            r = json.loads(l)
            if "ms_per_frame_extra" in r:
                lines.append(f"| {r['variant']} | {r['out']} | {r['ms_per_frame_extra']} |")
    return "\n".join(lines)


def sheet(out, data, dst, crop, methods):
    seq, sc, fr, x, y, w, h, title = crop
    fd = os.path.join(out, "frames", seq, f"x{sc}")
    ref = os.path.join(data, seq, "ref", f"{fr:04d}.png")
    tiles = [("native", ref)] + [(m, os.path.join(fd, m, f"{fr:04d}.png")) for m in methods]
    tiles = [(n, p) for n, p in tiles if os.path.exists(p)]
    z = 2
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    lab = 22
    im = Image.new("RGB", (cols * w * z, rows * (h * z + lab) + 30), (20, 20, 20))
    dr = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, 16)
    dr.text((6, 6), f"{seq} x{sc} frame {fr}: {title}", font=f, fill=(255, 255, 255))
    for i, (n, p) in enumerate(tiles):
        t = Image.open(p).convert("RGB").crop((x, y, x + w, y + h)).resize((w * z, h * z), Image.NEAREST)
        cx, cy = (i % cols) * w * z, 30 + (i // cols) * (h * z + lab)
        im.paste(t, (cx, cy + lab))
        dr.text((cx + 4, cy + 2), n, font=f, fill=(255, 230, 120))
    name = f"{seq}_x{sc}_f{fr}.png"
    im.save(os.path.join(dst, name))
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{HOME}/.cache/refrakt/upscale-eval/out")
    ap.add_argument("--data", default=f"{HOME}/.cache/refrakt/upscale-eval/data")
    ap.add_argument("--sheets", default=os.path.join(os.environ.get("REFRAKT_QA_DIR") or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "refrakt", "qa"), "upscale"))
    ap.add_argument("--sheet-methods", default="linear,fsr,sgsr,nis,nis@10,lanczos,a4k_m,a4k_vl,t_gt_hud,t_est_hud,t_est")
    a = ap.parse_args()
    res = load(a.out)
    methods = methods_of(res)
    for scale in ("1.5", "2"):
        for cls, seqs in CLASSES.items():
            print(f"\n### x{scale}, {cls} ({', '.join(seqs)})\n")
            print(table(res, seqs, scale, methods))
        print(f"\n### x{scale}, all except the real clip\n")
        print(table(res, [s for c in ("photo", "stylized", "anime") for s in CLASSES[c]], scale, methods))
    print("\n### GPU\n")
    print(timings(a.out))
    os.makedirs(a.sheets, exist_ok=True)
    sm = [m for m in a.sheet_methods.split(",") if m in methods]
    names = [sheet(a.out, a.data, a.sheets, c, sm) for c in CROPS]
    print("\nsheets:", ", ".join(names))


if __name__ == "__main__":
    main()
