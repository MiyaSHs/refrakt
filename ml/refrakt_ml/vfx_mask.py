# SPDX-License-Identifier: MIT-0
"""Invalid mask for additive hit VFX (slash trails, sparks, lightning, smoke) that are visible in RGB but not
written to depth (ggst). Model-free: bright and saturated ("hot") pixels, dilated, leave the valid mask; frames
with more than HOT_FRAME hot pixels (supers, heavy hits) are dropped by the bad-frame scan. Applies to the sets
in VFX_SETS (training, evaluation and the HQ refiner).

    python -m refrakt_ml.vfx_mask --name ggst [--frames 12]   # preview of the most-masked frames
"""
import os

import numpy as np
from PIL import Image

VFX_SETS = set(filter(None, os.environ.get("REFRAKT_VFX_SETS", "ggst").split(",")))


VFX_VERSION = 5  # bump when the mask changes (training cache key)
HOT_FRAME = 0.03  # frames with more hot pixels than this are dropped (supers / heavy hit VFX)


def hot_pixels(x):
    """(H,W,3) float 0..1 -> bool: bright and saturated (fire, sparks, lightning, energy slashes). White cloth,
    snow and clouds are unsaturated and stay; grey smoke / dust is not caught (documented)."""
    y = x @ np.array([0.299, 0.587, 0.114], np.float32)
    sat = x.max(-1) - x.min(-1)
    # cyan / blue (hue 160-250 deg) is sky and water in GGST stages; only near-white blue (lightning core) counts
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    hue = (np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) + 360) % 360
    blue = (hue > 160) & (hue < 250) & (y < 0.9)
    return (y > 0.75) & (sat > 0.45) & ~blue


def vfx_mask(rgb, inv=None, valid=None, dilate=8):
    """rgb (H,W,3) uint8 or float 0..1 -> (H,W) bool: hot pixels, dilated (glow halos, motion blur).

    A per-pixel test against smooth engine depth was tried and rejected: in GGST's cel-shaded scenes it masked
    white clothing, snow and clouds while missing large fire slashes (2026-12-09 previews)."""
    from scipy.ndimage import binary_dilation, binary_opening
    x = rgb.astype(np.float32)
    if x.max() > 1.5:
        x /= 255
    m = binary_opening(hot_pixels(x), iterations=1)
    return binary_dilation(m, iterations=dilate)


def far_clamp(inv, gap_bins=4):
    """GGST (UE reversed-Z, infinite far) writes the skybox as a plateau at the frame minimum (~1e-6..4e-6 inverse
    depth) and some stages put backdrop cards 1000-100000x beyond the fighters, behind an empty depth gap; all of
    it is marked valid. Dropped (treated as sky: invalid for loss and metrics, kept behind the foreground by the
    sky-far hinge): the minimum plateau, and everything beyond the first empty gap of >= gap_bins x 0.1 decades
    in log inverse depth on the far side of the median. Stages with continuous depth (no gap) keep their range."""
    inv = np.asarray(inv, np.float32)
    pos = inv > 0
    if pos.sum() < 100:
        return np.zeros(inv.shape, bool)
    li = np.log10(inv[pos])
    lo = float(li.min())
    out = pos & (np.log10(np.maximum(inv, 1e-30)) <= lo + np.log10(1.5))  # minimum plateau (skybox)
    if out.mean() < 0.005:
        out[:] = False
    keep = li[li > lo + np.log10(1.5)]
    if keep.size:
        med = float(np.median(keep))
        edges = np.arange(np.floor(keep.min() * 10) / 10, med + 0.1, 0.1)
        if edges.size > gap_bins + 1:
            h, _ = np.histogram(keep, bins=edges)
            run = 0
            for k in range(len(h) - 1, -1, -1):  # walk from the median toward the far side
                run = run + 1 if h[k] == 0 else 0
                if run >= gap_bins:
                    cut = edges[k]  # lower edge of the gap: drop everything farther
                    out |= pos & (np.log10(np.maximum(inv, 1e-30)) < cut)
                    break
    return out


def extra_invalid(rgb, inv):
    """-> (H,W) bool pixels to drop for a VFX_SETS frame: hit VFX (rgb resized to inv's size) | far-plane clamp."""
    rgb = np.asarray(rgb)
    if rgb.shape[:2] != np.shape(inv):
        rgb = np.asarray(Image.fromarray(rgb).resize((np.shape(inv)[1], np.shape(inv)[0]), Image.BILINEAR))
    return vfx_mask(rgb) | far_clamp(inv)


def frame_hot_share(stem):
    x = np.asarray(Image.open(stem + ".png").convert("RGB").reduce(4), np.float32) / 255
    return float(hot_pixels(x).mean())


def frame_mask(stem, valid=None):
    rgb = np.asarray(Image.open(stem + ".png").convert("RGB"))
    inv = np.asarray(np.load(stem + "_invdepth.npy", mmap_mode="r"), np.float32)
    if valid is None:
        valid = np.asarray(Image.open(stem + "_valid.png")) > 0
    if rgb.shape[:2] != inv.shape:
        rgb = np.asarray(Image.fromarray(rgb).resize((inv.shape[1], inv.shape[0]), Image.BILINEAR))
    return vfx_mask(rgb, inv, valid), rgb


def main():
    import argparse
    from .multidata import load_dataset
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=os.path.expanduser("~/.cache/refrakt/datasets"))
    ap.add_argument("--name", default="ggst")
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/refrakt/train-multi/qa-vfx"))
    a = ap.parse_args()
    root = os.path.join(a.datasets, a.name)
    from .badframes import bad_ids
    _, tr, te = load_dataset(root)
    ids = sorted(r["id"] for r in tr + te if r["id"] not in bad_ids(a.name))
    ids = [ids[i] for i in np.linspace(0, len(ids) - 1, min(a.sample, len(ids))).round().astype(int)]
    share = {}
    for i in ids:
        m, _ = frame_mask(os.path.join(root, i))
        share[i] = float(m.mean())
    v = np.array(list(share.values()))
    print(f"{a.name}: VFX mask share per frame: mean {v.mean():.4f}, p50 {np.median(v):.4f}, p90 {np.percentile(v, 90):.4f}, "
          f"max {v.max():.4f}; frames with > 1 %: {(v > 0.01).mean():.2f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    test = [i for i in ids if "-sd08-" in i]
    top = (sorted(share, key=lambda k: -share[k])[: a.frames // 2] + [ids[len(ids) // 3], ids[2 * len(ids) // 3]]
           + test[len(test) // 2: len(test) // 2 + 1])
    rows = []
    for i in top[: a.frames + 1]:
        m, rgb = frame_mask(os.path.join(root, i))
        ov = rgb.astype(np.float32).copy()
        fc = far_clamp(np.load(os.path.join(root, i) + "_invdepth.npy")) & ~m
        ov[m] = ov[m] * 0.35 + np.array([255, 0, 255]) * 0.65  # magenta: hit VFX
        ov[fc] = ov[fc] * 0.5 + np.array([0, 90, 255]) * 0.5  # blue: beyond the far cap (treated as sky)
        row = np.concatenate([rgb, ov.astype(np.uint8)], 1)
        rows.append(np.asarray(Image.fromarray(row).resize((960, round(960 * row.shape[0] / row.shape[1])))))
    Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(a.out, f"{a.name}_vfx.jpg"), quality=85)
    print("preview", os.path.join(a.out, f"{a.name}_vfx.jpg"))


if __name__ == "__main__":
    main()
