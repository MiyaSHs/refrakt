# SPDX-License-Identifier: MIT-0
"""Affine (scale + shift) alignment of relative inverse-depth maps. Torch, works on CPU and GPU."""
import torch


def fit_affine(pred, target, weight):
    """Weighted least squares s, b minimising sum w (s*pred + b - target)^2.
    pred/target/weight: (..., H, W) -> s, b of shape (...)."""
    w = weight.float()
    p, t = pred.float(), target.float()
    dims = (-2, -1)
    sw = w.sum(dims).clamp(min=1e-8)
    mp = (w * p).sum(dims) / sw
    mt = (w * t).sum(dims) / sw
    pc, tc = p - mp[..., None, None], t - mt[..., None, None]
    var = (w * pc * pc).sum(dims)
    s = (w * pc * tc).sum(dims) / var.clamp(min=1e-12)
    s = torch.where(var > 1e-12, s, torch.zeros_like(s))
    return s, mt - s * mp


def fit_affine_robust(pred, target, weight, iters=2, trim=0.2):
    """fit_affine, then refit `iters` times dropping the worst `trim` fraction of residuals (per image)."""
    s, b = fit_affine(pred, target, weight)
    w = weight.float()
    for _ in range(iters):
        r = (s[..., None, None] * pred + b[..., None, None] - target).abs()
        flat = torch.where(w > 0, r, torch.full_like(r, float("nan"))).flatten(-2)
        thr = torch.nanquantile(flat.float(), 1 - trim, dim=-1)
        thr = torch.nan_to_num(thr, nan=float("inf"))
        s, b = fit_affine(pred, target, w * (r <= thr[..., None, None]))
    return s, b


def apply_affine(x, s, b):
    return s[..., None, None] * x + b[..., None, None]


def to_inverse(depth):
    """Depth (may contain inf/nan/<=0) -> inverse depth, sky/inf -> 0."""
    d = depth.float()
    ok = torch.isfinite(d) & (d > 0)
    med = d[ok].median() if ok.any() else torch.tensor(1.0, device=d.device)
    inv = 1.0 / d.clamp(min=float(med) * 1e-4)
    return torch.where(ok, inv, torch.zeros_like(inv))
