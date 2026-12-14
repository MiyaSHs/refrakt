# SPDX-License-Identifier: MIT-0
"""Per-pixel arbitration between the two teachers (pure torch, no model code).

MoGe-3 is the default teacher (AbsRel .059 on TF2) but fails on fences / thin high-frequency structures,
where DA3MONO-LARGE is far better (fence frame: 1.63 vs .44). Rules, in order:
  1. thin structures (DA3 white/black top-hat: objects or gaps narrower than ~2r+1 px) and fence-like
     regions (dense image edges where DA3 resolves clearly more depth edges than MoGe) -> DA3, weight 1;
  2. teachers agree (relative difference < agree_tol) -> MoGe, weight 1;
  3. strong disagreement elsewhere -> the teacher whose depth edges coincide more with image edges, weight
     0.5; both poorly edge-consistent -> weight 0;
  4. sky / far (MoGe mask off and DA3 far) -> label 0 (infinitely far), weight 0.5; MoGe mask off but DA3
     not far -> DA3, weight 0.3.
Inputs are inverse depths already aligned into the same affine space (see align.py).
"""
import torch
import torch.nn.functional as F

SRC_NONE, SRC_MOGE, SRC_DA3, SRC_SKY = 0, 1, 2, 3


def _box(x, k):
    return F.avg_pool2d(x[None, None].float(), k, 1, k // 2, count_include_pad=False)[0, 0]


def _dilate(m, r):
    return F.max_pool2d(m[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0


def _maxf(x, r):
    return F.max_pool2d(x[None, None], 2 * r + 1, 1, r)[0, 0]


def _minf(x, r):
    return -_maxf(-x, r)


def _grad_mag(x):
    gx = F.pad(x[:, 2:] - x[:, :-2], (1, 1, 0, 0)) * 0.5
    gy = F.pad(x[2:, :] - x[:-2, :], (0, 0, 1, 1)) * 0.5
    return torch.sqrt(gx * gx + gy * gy)


def luminance(rgb):
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def image_edges(rgb, thr=0.06):
    return _grad_mag(luminance(rgb.float())) > thr


def depth_edges(inv, thr=0.04):
    return _grad_mag(torch.log(inv.float().clamp(min=1e-6))) > thr


def thin_structures(inv, r=3, rel=0.08):
    """Near objects / far gaps narrower than 2r+1 px: white and black top-hat on inverse depth."""
    x = inv.float()
    opening = _maxf(_minf(x, r), r)
    closing = _minf(_maxf(x, r), r)
    scale = x.clamp(min=1e-6)
    return ((x - opening) / scale > rel) | ((closing - x) / closing.clamp(min=1e-6) > rel)


def fence_like(rgb, moge, da3, win=15, img_density=0.2, ratio=1.5):
    ei = image_edges(rgb)
    di, dm, dd = _box(ei, win), _box(depth_edges(moge), win), _box(depth_edges(da3), win)
    return (di > img_density) & (dd > dm * ratio + 0.02)


def edge_consistency(inv, ei, win=31):
    """Fraction of the depth edges in a window that lie on (dilated) image edges."""
    de = depth_edges(inv)
    return _box(de & _dilate(ei, 1), win) / (_box(de, win) + 1e-3)


def arbitrate(rgb, moge, moge_mask, da3, agree_tol=0.25, thin_r=3):
    """rgb (3,H,W) 0..1; moge, da3 (H,W) inverse depth in one space; moge_mask (H,W) bool.
    -> label (H,W) float32, weight (H,W) float32 0..1, src (H,W) uint8."""
    moge, da3 = moge.float(), da3.float()
    label = moge.clone()
    weight = torch.ones_like(moge)
    src = torch.full(moge.shape, SRC_MOGE, dtype=torch.uint8, device=moge.device)

    rel = (moge - da3).abs() / torch.maximum(moge.abs(), da3.abs()).clamp(min=1e-6)
    disagree = rel > agree_tol
    ei = image_edges(rgb)
    ec_m, ec_d = edge_consistency(moge, ei), edge_consistency(da3, ei)
    d_better = ec_d > ec_m + 0.1
    both_bad = (ec_m < 0.3) & (ec_d < 0.3)
    label = torch.where(disagree & d_better, da3, label)
    src = torch.where(disagree & d_better, torch.full_like(src, SRC_DA3), src)
    weight = torch.where(disagree, torch.full_like(weight, 0.5), weight)
    weight = torch.where(disagree & both_bad & ~d_better, torch.zeros_like(weight), weight)

    special = _dilate(thin_structures(da3, thin_r) | fence_like(rgb, moge, da3), 3)
    label = torch.where(special, da3, label)
    weight = torch.where(special, torch.ones_like(weight), weight)
    src = torch.where(special, torch.full_like(src, SRC_DA3), src)

    off = ~moge_mask.bool()
    pos = da3[da3 > 0]
    far_thr = torch.quantile(pos[:: max(1, pos.numel() // 100000)], 0.05) if pos.numel() else torch.tensor(0.0, device=da3.device)
    sky = off & (da3 <= far_thr)
    label = torch.where(off & ~sky, da3, label)
    weight = torch.where(off & ~sky, torch.full_like(weight, 0.3), weight)
    src = torch.where(off & ~sky, torch.full_like(src, SRC_DA3), src)
    label = torch.where(sky, torch.zeros_like(label), label)
    weight = torch.where(sky, torch.full_like(weight, 0.5), weight)
    src = torch.where(sky, torch.full_like(src, SRC_SKY), src)
    src = torch.where(weight <= 0, torch.full_like(src, SRC_NONE), src)
    return label.clamp(min=0), weight, src
