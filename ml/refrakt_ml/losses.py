# SPDX-License-Identifier: MIT-0
"""Training losses on relative inverse depth. All take (B,H,W) tensors."""
import torch

from .align import apply_affine, fit_affine


def _scale(target, w):
    """Weighted mean absolute deviation of the target: makes losses invariant to the target's units."""
    sw = w.sum((-2, -1)).clamp(min=1e-8)
    m = (w * target).sum((-2, -1)) / sw
    return ((w * (target - m[..., None, None]).abs()).sum((-2, -1)) / sw).clamp(min=1e-6)


def ssi_loss(pred, target, w):
    """Scale-shift-invariant L1 (MiDaS-style): least-squares align pred to target per image, weighted mean
    abs residual divided by the target's spread. Returns (loss, aligned residual normalised, has_pixels)."""
    w = w.float()
    s, b = fit_affine(pred, target, w)
    sc = _scale(target, w)
    res = (apply_affine(pred.float(), s, b) - target.float()) / sc[..., None, None]
    per = (w * res.abs()).sum((-2, -1)) / w.sum((-2, -1)).clamp(min=1e-8)
    ok = w.sum((-2, -1)) > 16
    loss = per[ok].mean() if ok.any() else pred.sum() * 0
    return loss, res, ok


def gradient_loss(res, w, scales=4, coarse_only=None):
    """Multi-scale gradient matching on the normalised aligned residual (sharp edges / thin structures).
    coarse_only: optional (B,H,W) 0/1 mask where only the scales with step >= 4 are matched (faceted interiors)."""
    total, n = 0.0, 0
    w = w.float()
    for k in range(scales):
        step = 2 ** k
        wk = w if coarse_only is None or step >= 4 else w * (1 - coarse_only.float())
        r, m = res[:, ::step, ::step], wk[:, ::step, ::step]
        gx = (r[:, :, 1:] - r[:, :, :-1]).abs() * (m[:, :, 1:] * m[:, :, :-1])
        gy = (r[:, 1:, :] - r[:, :-1, :]).abs() * (m[:, 1:, :] * m[:, :-1, :])
        denom = m.sum().clamp(min=1.0)
        total = total + (gx.sum() + gy.sum()) / denom
        n += 1
    return total / n


def temporal_pair_loss(pred_t, pred_p, target_t, w_t, rgb_t, rgb_p, static_thr=0.02):
    """Real consecutive frames: where the colour did not change (static pixels), the predictions aligned
    with the SAME affine (fitted on frame t) must not change either -> penalises flicker."""
    s, b = fit_affine(pred_t.detach(), target_t, w_t)
    sc = _scale(target_t, w_t)
    static = ((rgb_t - rgb_p).abs().mean(1) < static_thr).float() * (w_t > 0).float()
    d = (apply_affine(pred_t, s, b) - apply_affine(pred_p, s, b)).abs() / sc[..., None, None]
    return (static * d).sum() / static.sum().clamp(min=1.0)


def warp_prev(pred_prev, flow):
    """pred_prev (B,H,W) sampled at p + flow(p) (flow (B,2,H,W), current -> previous px) -> (warped, in-bounds)."""
    B, H, W = pred_prev.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=flow.device, dtype=flow.dtype),
                            torch.arange(W, device=flow.device, dtype=flow.dtype), indexing="ij")
    px, py = xs + flow[:, 0], ys + flow[:, 1]
    grid = torch.stack([2 * px / max(W - 1, 1) - 1, 2 * py / max(H - 1, 1) - 1], -1)
    wp = torch.nn.functional.grid_sample(pred_prev[:, None].float(), grid.float(), mode="bilinear",
                                         padding_mode="border", align_corners=True)[:, 0]
    inb = (px >= 0) & (px <= W - 1) & (py >= 0) & (py <= H - 1)
    return wp, inb


def flow_consistency_loss(pred_cur, pred_prev, flow, mask, min_px=64):
    """Temporal-consistency regulariser (no label): the previous frame's prediction carried along the engine motion
    must match the current one on valid, non-occluded pixels, up to a per-pair scale / shift (refraktd's range
    tracker absorbs global changes; what is left is local wobble). Normalised by the current prediction's MAD,
    so it is scale-invariant. Mean over pairs with >= min_px usable pixels."""
    wp, inb = warp_prev(pred_prev, flow)
    m = mask.float() * inb.float()
    n = m.sum((-2, -1))
    ok = n >= min_px
    if not ok.any():
        return pred_cur.sum() * 0
    pc = pred_cur.float()
    s, b = fit_affine(wp.detach(), pc.detach(), m)
    sc = _scale(pc.detach(), m)
    d = (apply_affine(wp, s, b) - pc).abs() / sc[..., None, None]
    per = (m * d).sum((-2, -1)) / n.clamp(min=1.0)
    return per[ok].mean()


def shift_consistency_loss(pred_a, pred_b, dx, dy):
    """Synthetic pair: view b is view a shifted by (dx, dy) px (b[y, x] = a[y+dy, x+dx]) with different
    photometric noise. Overlaps must agree up to an affine (fitted b->a)."""
    losses = []
    H, W = pred_a.shape[-2:]
    for i in range(pred_a.shape[0]):
        x, y = int(dx[i]), int(dy[i])
        a = pred_a[i, y:, x:]
        b_ = pred_b[i, : H - y, : W - x]
        w = torch.ones_like(a)
        s, sh = fit_affine(b_[None], a.detach()[None], w[None])
        sc = _scale(a.detach()[None], w[None])
        losses.append(((apply_affine(b_[None], s, sh) - a[None]).abs().mean()) / sc[0])
    return torch.stack(losses).mean()


def _maxpool(x, r):
    return torch.nn.functional.max_pool2d(x[:, None], 2 * r + 1, 1, r)[:, 0]


def halo_band(target, w, near=3, far=30, gap=1.25):
    """(B,H,W) 0/1 GT-only mask of the background side next to depth discontinuities: valid pixels 3-30 px from a
    GT edge (a jump of >= gap x within 3x3) whose inverse depth is >= gap x below the nearest-30-px edge foreground
    level. This is where a model bending the background away from the camera makes GTAO draw a dark ring."""
    v = (w > 0).float()
    t = torch.where(v > 0, target.float().clamp(min=1e-8), torch.zeros_like(v))
    tmax = _maxpool(t, 1)
    tmin = -_maxpool(-torch.where(v > 0, t, torch.full_like(t, 1e30)), 1)
    e = ((tmax >= gap * tmin) & (tmin > 0) & (v > 0)).float()
    fgl = _maxpool(t * e, far)  # foreground level of edges within `far` px
    band = _maxpool(e, far) * (1 - _maxpool(e, near - 1))
    return band * v * (t * gap <= fgl).float()


def halo_loss(res, target, w, near=3, far=30):
    """Anti-AO-halo term (2026-12-14, GT only): weighted L1 of the normalised aligned residual (ssi_loss: per-image
    scale / shift fit) on halo_band - the background just outside silhouettes must sit at the GT level, not sink
    away. 0 for a perfect prediction; mean over samples that have a band."""
    m = halo_band(target, w, near, far) * w.float()
    den = m.sum((-2, -1))
    ok = den > 16
    if not ok.any():
        return res.sum() * 0
    per = (m * res.abs()).sum((-2, -1)) / den.clamp(min=1e-8)
    return per[ok].mean()


def edge_band(target, w, thr=0.08, r=2, thin_k=3, thin_thr=0.15):
    """Weight map (B,H,W) of depth-edge bands and thin structures from the (relative inverse depth) target.
    Edges: |log t| central difference > thr on valid pixels, dilated by r (weight 1). Thin: white top-hat of t
    (a near structure at most 2*thin_k+1 px wide) larger than thin_thr * t (weight 2)."""
    v = (w > 0).float()
    lt = torch.log(target.float().clamp(min=1e-6))
    e = torch.zeros_like(lt)
    gx = (lt[:, :, 2:] - lt[:, :, :-2]).abs() * v[:, :, 2:] * v[:, :, :-2]
    gy = (lt[:, 2:, :] - lt[:, :-2, :]).abs() * v[:, 2:, :] * v[:, :-2, :]
    e[:, :, 1:-1] = torch.maximum(e[:, :, 1:-1], (gx > thr).float())
    e[:, 1:-1, :] = torch.maximum(e[:, 1:-1, :], (gy > thr).float())
    band = _maxpool(e, r)
    t = torch.where(v > 0, target.float(), torch.zeros_like(lt))
    opened = _maxpool(-_maxpool(-t, thin_k), thin_k)  # erosion then dilation
    thin = ((t - opened) > thin_thr * t.clamp(min=1e-6)).float() * v
    return (band + 2 * _maxpool(thin, 1)).clamp(max=2) * v


def facet_interior(target, w, faceted, r=3):
    """(B,H,W) 0/1: valid GT pixels >= r px away from any depth edge, on samples from faceted datasets."""
    e = (edge_band(target, w, r=0) > 0).float()
    inner = (w > 0).float() * (1 - _maxpool(e, r)) * (1 - _maxpool((w <= 0).float(), r))
    return inner * faceted.float().view(-1, 1, 1)


def lowpass_interior(target, inner, sigma=2.0):
    """GT low-passed inside `inner` only (normalised convolution over interior pixels, so silhouettes never mix);
    flat-facet creases below ~2 sigma px disappear. Outside `inner` the GT is unchanged."""
    import torch.nn.functional as F
    k = torch.exp(-torch.arange(-4, 5, device=target.device, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()

    def blur(x):
        x = F.pad(x[:, None], (4, 4, 4, 4), mode="replicate")
        return F.conv2d(F.conv2d(x, k.view(1, 1, 1, 9)), k.view(1, 1, 9, 1))[:, 0]
    t = target.float()
    num, den = blur(t * inner), blur(inner)
    return torch.where((inner > 0) & (den > 0.3), num / den.clamp(min=1e-6), t)


def smooth_loss(pred, inner, rgb, alpha=10.0):
    """Edge-aware second-order smoothness of the prediction (normalised by its own spread) inside `inner`,
    weighted exp(-alpha |grad I|): no curvature where the image shows none. rgb (B,3,H,W) 0..1."""
    p = pred.float()
    p = p / _scale(p, torch.ones_like(p))[..., None, None]
    gi = rgb.float().mean(1)
    wx = torch.exp(-alpha * (gi[:, :, 2:] - gi[:, :, :-2]).abs()) * inner[:, :, 1:-1] * inner[:, :, 2:] * inner[:, :, :-2]
    wy = torch.exp(-alpha * (gi[:, 2:, :] - gi[:, :-2, :]).abs()) * inner[:, 1:-1, :] * inner[:, 2:, :] * inner[:, :-2, :]
    lx = (p[:, :, 2:] - 2 * p[:, :, 1:-1] + p[:, :, :-2]).abs()
    ly = (p[:, 2:, :] - 2 * p[:, 1:-1, :] + p[:, :-2, :]).abs()
    return ((wx * lx).sum() + (wy * ly).sum()) / (wx.sum() + wy.sum()).clamp(min=1.0)


def edge_loss(res, w, band, no_grad=None):
    """Edge-aware term on the normalised aligned residual (from ssi_loss): L1 and 2-scale gradient matching,
    both restricted to the edge/thin band so the few edge pixels are not drowned by flat regions.
    no_grad: optional (B,) 0/1 - samples whose GT is float16 (terraced) get the L1 part only."""
    bw = band * w.float()
    l1 = (bw * res.abs()).sum() / bw.sum().clamp(min=1.0)
    gw = bw if no_grad is None else bw * (1 - no_grad.float()).view(-1, 1, 1)
    g = 0.0
    for step in (1, 2):
        r, m = res[:, ::step, ::step], gw[:, ::step, ::step]
        gx = (r[:, :, 1:] - r[:, :, :-1]).abs() * torch.minimum(m[:, :, 1:], m[:, :, :-1])
        gy = (r[:, 1:, :] - r[:, :-1, :]).abs() * torch.minimum(m[:, 1:, :], m[:, :-1, :])
        g = g + (gx.sum() + gy.sum()) / m.sum().clamp(min=1.0)
    return l1 + 0.5 * g


def distill_grad_loss(pred, teacher, mask):
    """Edge-sharpness distillation: gradients of pred (affine-aligned to the teacher) must match the teacher's
    at the teacher's own depth edges, on `mask` (weight) pixels, i.e. where the teacher is trusted."""
    m = mask.float()
    ok = m.sum((-2, -1)) > 64
    if not ok.any():
        return pred.sum() * 0
    pred, teacher, m = pred[ok], teacher[ok], m[ok]
    s, b = fit_affine(pred, teacher, m)
    sc = _scale(teacher, m)
    d = (apply_affine(pred.float(), s, b) - teacher.float()) / sc[..., None, None]
    bm = edge_band(teacher, m, r=1) * m
    gx = (d[:, :, 1:] - d[:, :, :-1]).abs() * torch.minimum(bm[:, :, 1:], bm[:, :, :-1])
    gy = (d[:, 1:, :] - d[:, :-1, :]).abs() * torch.minimum(bm[:, 1:, :], bm[:, :-1, :])
    return (gx.sum() + gy.sum()) / bm.sum().clamp(min=1.0)


def flat_loss(res, target, w, rgb, tex_boost=3.0):
    """Effects-QA term (texture copying -> AO/GI darkening texture detail), real depth only: where the engine
    inverse depth is locally planar, the aligned prediction must be planar too. Penalises |Laplacian| of the
    normalised residual on planar pixels, tex_boost x on planar pixels with strong colour gradients."""
    from .qa_masks import colour_grad, laplacian, planar_mask
    with torch.no_grad():
        pm = planar_mask(target.float(), w > 0)
        m = pm.float() * (1 + (tex_boost - 1) * (colour_grad(rgb.float()) > 0.06).float())
    return (m * laplacian(res).abs()).sum() / m.sum().clamp(min=1.0)


def sky_far_loss(pred, target, w, sky, q=0.02, margin=0.0, erode=0):
    """Engine far plane / sky (invalid, connected to the top border) must come out farther than the farthest
    real geometry: hinge on the aligned inverse depth above the q-quantile of the valid target, in units of the
    target's spread. Images without sky contribute 0."""
    s, b = fit_affine(pred.detach(), target, w.float())
    al = apply_affine(pred.float(), s, b)
    sc = _scale(target, w.float())
    tot, n = pred.sum() * 0, 0
    for i in range(pred.shape[0]):
        sk = sky[i] > 0.5
        if erode:  # true sky only: away from silhouettes, where far geometry meets the far plane
            sk = -torch.nn.functional.max_pool2d(-sk.float()[None, None], 2 * erode + 1, 1, erode)[0, 0] > 0.5
        v = w[i] > 0
        if sk.sum() < 64 or v.sum() < 64:
            continue
        ref = torch.quantile(target[i][v].float()[:: max(1, int(v.sum()) // 50000)], q)
        # margin: only sky predicted nearer than ref + margin * spread is penalised (leaves the far range free)
        term = torch.relu(al[i][sk] - ref - margin * sc[i]).mean() / sc[i]
        if torch.isfinite(term):  # degenerate fits (tiny weight) give inf: skip the frame
            tot = tot + term
            n += 1
    return tot / max(n, 1)


def log_depth_loss(pred, target, w, min_range=0.0):
    """Far-range term: scale-invariant log loss (SILog, lambda .85) between the depth implied by the affine-aligned
    prediction and the GT depth. Inverse-depth SSI lets far terrain collapse onto the fitted shift (palworld:
    inverse-depth range ~1e4); in log depth those pixels cost as much as near ones. The affine (s, b) is the
    detached inverse-depth fit; the aligned value is kept positive with a soft floor at 1/4 of the GT's 0.5 %
    quantile. Frames whose GT p99/p1 inverse-depth range is below min_range are skipped. Real depth only."""
    w = w.float()
    s, b = fit_affine(pred.detach(), target, w)
    al = apply_affine(pred.float(), s, b)
    tot, n = pred.sum() * 0, 0
    for i in range(pred.shape[0]):
        v = (w[i] > 0) & (target[i] > 0)
        if v.sum() < 256:
            continue
        t = target[i][v].float()
        q = torch.quantile(t[:: max(1, t.numel() // 50000)], torch.tensor([0.005, 0.01, 0.99], device=t.device))
        if q[2] / q[1].clamp(min=1e-12) < min_range:
            continue
        eps = torch.maximum(q[0] * 0.25, q[2] * 1e-6)  # q[0] can be denormal-small
        x = al[i][v] / eps
        # log(eps * softplus(x)), stable: log(softplus(x)) ~ x down to -8, then a log-growing tail so pixels that
        # collapsed far past the shift keep a (decaying) gradient without dominating the batch
        tail = -8 - torch.log1p((-8 - x).clamp(min=0))
        la = torch.log(eps) + torch.where(x < -8, tail, torch.log(torch.nn.functional.softplus(x.clamp(min=-8))))
        d = torch.log(t) - la  # = log(depth_pred) - log(depth_gt)
        ww = w[i][v]
        m = (ww * d).sum() / ww.sum()
        term = torch.sqrt(((ww * d * d).sum() / ww.sum() - 0.85 * m * m).clamp(min=1e-8))
        if torch.isfinite(term):
            tot = tot + term
            n += 1
    return tot / max(n, 1)


def interior_kd_loss(pred, prior, pmask, target, gt_w, r=3):
    """Light teacher regulariser for the main track (2026-12-11): ONLY inside object interiors - valid GT pixels
    >= r px from any GT depth edge - pred must look like the frozen teacher (DA3-Mono-L zero-shot, cached prior),
    which is ~4-5x cleaner inside characters. The teacher is scale/shift-aligned to pred over those pixels only;
    L1 of the normalised difference + gradient matching there. Silhouettes, separation and ordering get no
    teacher signal: they come from the real GT alone. Never a label: GT terms stay the main loss."""
    m = pmask.float() * (gt_w > 0).float()
    e = (edge_band(target, gt_w, r=0) > 0).float()
    m = m * (1 - _maxpool(e, r)) * (1 - _maxpool((gt_w <= 0).float(), r))
    ok = m.sum((-2, -1)) > 256
    if not ok.any():
        return pred.sum() * 0
    pred, prior, m = pred[ok].float(), prior[ok].float(), m[ok]
    s, b = fit_affine(prior, pred.detach(), m)  # teacher -> student's own scale: no pull on the global range
    sc = _scale(pred.detach(), m)
    d = (pred - apply_affine(prior, s, b)) / sc[..., None, None]
    l1 = (m * d.abs()).sum() / m.sum().clamp(min=1.0)
    gx = (d[:, :, 1:] - d[:, :, :-1]).abs() * m[:, :, 1:] * m[:, :, :-1]
    gy = (d[:, 1:, :] - d[:, :-1, :]).abs() * m[:, 1:, :] * m[:, :-1, :]
    return l1 + (gx.sum() + gy.sum()) / m.sum().clamp(min=1.0)


def prior_loss(pred, prior, pmask, gt_w, sky, base=0.25):
    """Prior preservation (HQ fine-tune): pred, affine-aligned to the frozen zero-shot prior (scale/shift fit over the
    whole frame), must stay close to it. Per-pixel weight: `base` everywhere, +1 where the GT is absent (sky, far
    background, invalid), +1 on the engine sky, +1 on the prior's depth-edge / thin-structure band; L1 of the
    normalised residual + gradient matching on that band. pmask (B,H,W) = 1 where a prior exists."""
    m = pmask.float()
    ok = m.sum((-2, -1)) > 64
    if not ok.any():
        return pred.sum() * 0
    pred, prior, m, gt_w, sky = pred[ok], prior[ok].float(), m[ok], gt_w[ok], sky[ok]
    s, b = fit_affine(pred, prior, m)
    sc = _scale(prior, m)
    d = (apply_affine(pred.float(), s, b) - prior) / sc[..., None, None]
    band = edge_band(prior, m, r=1)
    wgt = m * (base + (gt_w <= 0).float() + sky.float() + band.clamp(max=1))
    l1 = (wgt * d.abs()).sum() / wgt.sum().clamp(min=1.0)
    bm = band * m
    gx = (d[:, :, 1:] - d[:, :, :-1]).abs() * torch.minimum(bm[:, :, 1:], bm[:, :, :-1])
    gy = (d[:, 1:, :] - d[:, :-1, :]).abs() * torch.minimum(bm[:, 1:, :], bm[:, :-1, :])
    return l1 + 0.5 * (gx.sum() + gy.sum()) / bm.sum().clamp(min=1.0)
