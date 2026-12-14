# SPDX-License-Identifier: MIT-0
# Side-by-side QA images from refrakt dumps:  montage.py DUMPDIR OUTDIR PREFIX
# Per dump: <prefix>_<tag>.png = source | processed (top), |diff| x4 | provider views (bottom),
# plus <prefix>_<tag>_crop.png (1:1 centre crop source | processed) for detail.
import sys, os, json, glob
import numpy as np
from PIL import Image, ImageDraw

src_dir, out_dir, prefix = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out_dir, exist_ok=True)
TW = 960  # tile width


def hsv2rgb(h, s, v):
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    r = np.choose(i, [v, q, p, p, t, v]); g = np.choose(i, [t, v, v, q, p, p]); b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], -1)


def motion_vis(mv, conf=None, scale=16.0):
    mag = np.hypot(mv[..., 0], mv[..., 1])
    hue = np.arctan2(mv[..., 1], mv[..., 0]) / (2 * np.pi) + 0.5
    rgb = hsv2rgb(hue, np.clip(mag / scale, 0, 1), np.ones_like(mag))  # white = still
    if conf is not None:
        rgb = rgb * (0.25 + 0.75 * np.clip(conf, 0, 1))[..., None]
    return rgb


def tile(a, label):
    a = np.nan_to_num(np.asarray(a, np.float32), nan=0.0)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, -1)
    img = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)) if a.dtype != np.uint8 else Image.fromarray(a)
    h = round(img.height * TW / img.width)
    img = img.resize((TW, h), Image.BILINEAR)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 8 * len(label) + 10, 16], fill=(0, 0, 0))
    d.text((5, 3), label, fill=(255, 255, 0))
    return img


def grid(rows):
    w = max(sum(t.width for t in r) for r in rows); h = sum(max(t.height for t in r) for r in rows)
    g = Image.new('RGB', (w, h), (40, 40, 40)); y = 0
    for r in rows:
        x = 0
        for t in r:
            g.paste(t, (x, y)); x += t.width
        y += max(t.height for t in r)
    return g


notes = {}
for d in sorted(glob.glob(src_dir + '/*/info.json')):
    d = os.path.dirname(d)
    info = json.load(open(d + '/info.json'))
    tag = os.path.basename(d).split('_', 1)[1]
    src = np.asarray(Image.open(d + '/source.png'), np.float32) / 255
    proc = np.asarray(Image.open(d + '/processed.png'), np.float32) / 255
    diff = np.abs(proc - src)
    stats = {'mean_abs_diff': float(diff.mean()), 'max_abs_diff': float(diff.max()),
             'mean_src': float(src.mean()), 'mean_proc': float(proc.mean()),
             'magenta_px': int(((proc[..., 0] == 1) & (proc[..., 1] == 0) & (proc[..., 2] == 1)).sum())}
    bottom = [tile(np.clip(diff * 4, 0, 1), '|processed - source| x4')]
    imgs = info['images']
    if 'motion' in imgs:
        mv = np.load(d + '/motion.npy').astype(np.float32)
        conf = np.load(d + '/motion.2.npy').astype(np.float32)[..., 0] if 'motion.2' in imgs else None
        bottom.append(tile(motion_vis(mv[..., :2], conf), 'motion (white=still, hue=dir, dark=low conf)'))
        stats['motion_nan'] = int(np.isnan(mv).sum())
        if conf is not None:
            stats['conf_mean'] = float(conf.mean())
    if 'depth' in imgs:
        dep = np.load(d + '/depth.npy').astype(np.float32)[..., 0]
        stats['depth_min'], stats['depth_max'], stats['depth_nan'] = float(np.nanmin(dep)), float(np.nanmax(dep)), int(np.isnan(dep).sum())
        bottom.append(tile(np.clip(dep, 0, 1), 'depth R (inverse: white=near)'))
    if 'hud_mask' in imgs:
        hm = np.load(d + '/hud_mask.npy').astype(np.float32)[..., 0]
        stats['hud_frac'] = float((hm > 0.5).mean())
        bottom.append(tile(np.clip(hm, 0, 1), 'hud_mask (white=static overlay)'))
    top = [tile(src, 'source'), tile(proc, 'processed: ' + ','.join(info['chain']))]
    grid([top, bottom[:2]] + ([bottom[2:]] if len(bottom) > 2 else [])).save(f'{out_dir}/{prefix}_{tag}.png', optimize=False)
    H, W = src.shape[:2]; cy, cx = H // 2, W // 2
    cs = (slice(cy - 270, cy + 270), slice(cx - 480, cx + 480))
    grid([[Image.fromarray((src[cs] * 255).astype(np.uint8)), Image.fromarray((proc[cs] * 255).astype(np.uint8))]]).save(
        f'{out_dir}/{prefix}_{tag}_crop.png')
    notes[tag] = stats
    print(tag, json.dumps(stats))
json.dump(notes, open(f'{out_dir}/{prefix}_stats.json', 'w'), indent=1)
