# SPDX-License-Identifier: MIT-0
"""Per-sample file access shared by the loaders, so datasets may use compact files.

RGB:            <id>.png (lossless, capture sets) | <id>.jpg / <id>.webp (synthetic studio, q95)
Inverse depth:  <id>_invdepth.npy (float32, memory-mapped) | <id>_invdepth.npz (key "inv", float32; old files float16, compressed)
Valid mask:     <id>_valid.png (unchanged)
"""
import os

import numpy as np

RGB_EXTS = (".png", ".jpg", ".webp")


def rgb_path(stem):
    for e in RGB_EXTS:
        p = stem + e
        if os.path.exists(p):
            return p
    return None


def has_rgb(stem):
    return rgb_path(stem) is not None


def read_rgb(stem):
    """-> uint8 HxWx3 RGB."""
    from PIL import Image
    return np.asarray(Image.open(rgb_path(stem) or stem + ".png").convert("RGB"))


def has_invdepth(stem):
    return os.path.exists(stem + "_invdepth.npy") or os.path.exists(stem + "_invdepth.npz")


def invdepth_dtype(stem):
    """-> 'float16' / 'float32' / None: how the GT inverse depth is stored. Float16 GT is terraced on smooth
    surfaces (2026-12-13: relative step 2^-11, 26-56 % equal neighbours on smooth interiors), so training keeps
    only coarse-scale gradient terms on it."""
    p = stem + "_invdepth.npy"
    if os.path.exists(p):
        return str(np.load(p, mmap_mode="r").dtype)
    p = stem + "_invdepth.npz"
    if os.path.exists(p):
        with np.load(p) as z:
            return str(z["inv"].dtype)
    return None


def read_invdepth(stem, mmap=True):
    """-> float32 HxW inverse depth (0 = invalid) or None."""
    p = stem + "_invdepth.npy"
    if os.path.exists(p):
        return np.load(p, mmap_mode="r" if mmap else None).astype(np.float32)
    p = stem + "_invdepth.npz"
    if os.path.exists(p):
        with np.load(p) as z:
            return z["inv"].astype(np.float32)
    return None
