# SPDX-License-Identifier: MIT-0
"""TF2 benchmark (80 frames with real engine depth): AbsRel, delta1, edge-band AbsRel, depth-edge F1.

    python -m refrakt_ml.evaluate --data TF2SET [--ckpt student.pt | --onnx model.onnx | --da2s] [--res 518x294]
                                  [--limit N] [--ids-file fence_ids.txt] [--json out.json]

Protocol (same as the depth benchmark the baselines in docs/ml-plan.md come from): ground truth at half
resolution (960x540, every 2nd pixel of the 1080p inverse depth); prediction bilinearly resized to that;
per-frame least-squares affine fit in INVERSE depth on valid pixels (clamped at half the smallest true
inverse depth), metrics in depth. Depth edges: |log d| central difference > 0.1 on the eroded valid mask;
F1 with 2 px tolerance; edge band = edges dilated by 3 px. Also reports the depth-space affine variant.
Means over frames (as the benchmark table printed) and medians (as docs/ml-plan.md quotes).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .data import normalize

EH, EW = 540, 960
KEYS = ["absrel", "d1", "absrel_edge", "eF1", "eP", "eR", "absrel_D", "d1_D", "tex", "sky", "absrel_pow", "logrmse", "g", "glog", "range", "sky_rank", "sep", "bleed", "inoise", "inoise_gt", "sep_global", "bleed_global", "edge_dip", "d1_cap"]


def dilate(m, r):
    return F.max_pool2d(m[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0


def depth_edges(logd, valid, thr=0.1):
    e = torch.zeros_like(valid)
    gx = (logd[:, 2:] - logd[:, :-2]).abs()
    vx = valid[:, 2:] & valid[:, :-2]
    gy = (logd[2:, :] - logd[:-2, :]).abs()
    vy = valid[2:, :] & valid[:-2, :]
    e[:, 1:-1] |= (gx > thr) & vx
    e[1:-1, :] |= (gy > thr) & vy
    return e


def prepare_gt(inv, valid, tex=None, sky=None, mask=None):
    """inv, valid at evaluation resolution -> dict used by metrics(). tex / sky: optional effects-QA masks
    (qa_masks.texture_mask / sky_mask) for the texture-copy and sky-farthest metrics."""
    v = valid & (inv > 0)
    d = torch.where(v, 1 / inv.clamp(min=1e-12), torch.zeros_like(inv))
    ve = ~dilate(~v, 2)
    e = depth_edges(torch.log(d.clamp(min=1e-6)), ve) & ve
    g = {"inv": inv, "d": d.clamp(min=1e-6), "v": v, "ve": ve, "e": e, "band": dilate(e, 3), "tex": tex, "sky": sky}
    if mask is not None and mask.any():  # exact character mask (synthetic studio): silhouettes = its boundary only
        m = mask.bool()
        g["e_sep"] = e & dilate(dilate(m, 1) & ~(~dilate(~m, 1)), 1)  # GT jumps on the mask boundary (no floor contacts)
        g["mask_in"] = ~dilate(~m, 4)  # character interior, 4 px in
    return g


SEP_GAP = 1.25     # silhouette: GT depth jumps by >= 25 % across the edge (far / near depth ratio)
SEP_RECOVER = 0.5  # separation: the predicted step recovers >= 50 % of the GT gap within 2 px of the true edge
BLEED_X = 0.25     # bleed: a pixel 2-8 px from the silhouette is pulled > 25 % of the gap toward the other side
SEP_MAX = 4000     # silhouette pixels sampled per frame
SEP_LOCAL_R = 32   # local fit (2026-12-13): scale + shift in inverse depth on the 65x65 window around each silhouette
                   # pixel, both sides included, Huber IRLS; the global fit let a far-range offset (DA3's raised far
                   # floor on cp2077) shrink every step against the background


def _local_fit(al, gi, v, ys, xs, R=SEP_LOCAL_R, iters=4, chunk=512):
    """Per point: robust scale + shift mapping al to gi on the (2R+1)^2 window. -> (s >= 0, b, ok)"""
    H, W = gi.shape
    o = torch.arange(-R, R + 1, device=gi.device)
    S, B, OK = [], [], []
    for i in range(0, ys.numel(), chunk):
        y, x = ys[i:i + chunk], xs[i:i + chunk]
        ry, rx = y[:, None, None] + o[None, :, None], x[:, None, None] + o[None, None, :]
        m = ((ry >= 0) & (ry < H) & (rx >= 0) & (rx < W))
        yy, xx = ry.clamp(0, H - 1), rx.clamp(0, W - 1)
        m = (m & v[yy, xx]).flatten(1).float()
        P, T = al[yy, xx].flatten(1).float(), gi[yy, xx].flatten(1).float()
        sc = T.abs().amax(1, keepdim=True).clamp(min=1e-12)  # work in units of the window's GT range
        P, T = P / sc, T / sc
        w = m.clone()
        for _ in range(iters):
            sw = w.sum(1, keepdim=True).clamp(min=1e-9)
            mp, mt = (w * P).sum(1, keepdim=True) / sw, (w * T).sum(1, keepdim=True) / sw
            var = (w * (P - mp) ** 2).sum(1, keepdim=True)
            sl = (w * (P - mp) * (T - mt)).sum(1, keepdim=True) / var.clamp(min=1e-20)
            b = mt - sl * mp
            r = (sl * P + b - T).abs()
            med = torch.where(m > 0, r, torch.full_like(r, float("nan"))).nanmedian(1, keepdim=True).values
            c = (1.345 * 1.4826 * med).nan_to_num(1.0).clamp(min=1e-6)
            w = m * (c / r.clamp(min=1e-12)).clamp(max=1.0)
        S.append(sl[:, 0].clamp(min=0))
        B.append(b[:, 0] * sc[:, 0])
        OK.append((var[:, 0] > 1e-12) & (m.sum(1) >= 64))
    return torch.cat(S), torch.cat(B), torch.cat(OK)


def separation(al, g, seed=0, local=False):
    """Foreground / background separation at GT depth discontinuities (what parallax and the post effects show:
    a character must not be glued to the wall). al: prediction affinely aligned to GT inverse depth.
    For each silhouette pixel (GT edge with a >= SEP_GAP depth jump; near side = foreground), a 25x25 patch:
      fg / bg side = GT inverse depth above / below the mid-level of the 5x5 around the edge pixel
      plateau      = pixels 9-12 px from any GT edge, per side (GT and prediction)
      sep    the predicted step mean(fg) - mean(bg) over pixels <= 2 px from the edge is >= SEP_RECOVER x the GT
             step there (correct sign, within 2 px)
      bleed  pixels 2-8 px from the edge whose prediction is pulled toward the other side by > BLEED_X of the GT
             gap, relative to that side's own predicted plateau (bg pulled forward, fg pulled back; the GT's own
             slope inside the band is subtracted)
    local: re-fit scale + shift per silhouette pixel on its 65x65 window (_local_fit) before measuring, so a
    model is judged on the steps it draws, not on how one global fit spreads its far range (pass the UNclamped
    globally aligned prediction).
    -> (sep: fraction of silhouette pixels, bleed: fraction of band pixels), nan when the frame has none."""
    gi, v, ge = g["inv"], g["ve"], g.get("e_sep", g["e"])
    if "sep_masks" not in g:
        g["sep_masks"] = (dilate(ge, 2), dilate(ge, 8) & ~dilate(ge, 1), dilate(ge, 12) & ~dilate(ge, 8))
    near, band, ring = g["sep_masks"]
    ys, xs = torch.nonzero(ge, as_tuple=True)
    if ys.numel() == 0:
        return float("nan"), float("nan")
    if ys.numel() > SEP_MAX:
        idx = torch.randperm(ys.numel(), generator=torch.Generator().manual_seed(seed))[:SEP_MAX].to(ys.device)
        ys, xs = ys[idx], xs[idx]
    R = 12
    o = torch.arange(-R, R + 1, device=gi.device)
    H, W = gi.shape
    ry, rx = ys[:, None, None] + o[None, :, None], xs[:, None, None] + o[None, None, :]
    inside = (ry >= 0) & (ry < H) & (rx >= 0) & (rx < W)
    yy, xx = ry.clamp(0, H - 1), rx.clamp(0, W - 1)

    def P(m):
        return m[yy, xx]
    G, A, V = P(gi).float(), P(al).float(), P(v) & inside
    c, cv = G[:, R - 2:R + 3, R - 2:R + 3], V[:, R - 2:R + 3, R - 2:R + 3]
    hi = torch.where(cv, c, torch.full_like(c, -1e30)).flatten(1).max(1).values
    lo = torch.where(cv, c, torch.full_like(c, 1e30)).flatten(1).min(1).values
    keep = (lo > 0) & (hi >= SEP_GAP * lo)
    if keep.sum() < 10:
        return float("nan"), float("nan")
    G, A, V, hi, lo = G[keep], A[keep], V[keep], hi[keep], lo[keep]
    if local:
        s_, b_, ok_ = _local_fit(al, gi, g["v"], ys[keep], xs[keep])
        A = s_[:, None, None] * A + b_[:, None, None]
        if ok_.sum() < 10:
            return float("nan"), float("nan")
        G, A, V, hi, lo = G[ok_], A[ok_], V[ok_], hi[ok_], lo[ok_]
        keep = keep.clone()
        keep[keep.clone()] = ok_
    mid = ((hi + lo) / 2)[:, None, None]
    fg, bg = V & (G > mid), V & (G <= mid)
    nr, bd, rg = P(near)[keep] & V, P(band)[keep] & V, P(ring)[keep] & V

    def mean(x, m):
        n = m.flatten(1).sum(1)
        return (x * m).flatten(1).sum(1) / n.clamp(min=1), n
    gf, nf = mean(G, fg & nr)
    gb, nb = mean(G, bg & nr)
    pf, pb = mean(A, fg & nr)[0], mean(A, bg & nr)[0]
    ok = (nf > 0) & (nb > 0) & (gf > gb)
    sep = ((pf - pb) >= SEP_RECOVER * (gf - gb))[ok].float()
    Gf, n1 = mean(G, fg & rg)
    Gb, n2 = mean(G, bg & rg)
    Pf, Pb = mean(A, fg & rg)[0], mean(A, bg & rg)[0]
    gap = (Gf - Gb).clamp(min=1e-12)[:, None, None]
    okb = ((n1 > 0) & (n2 > 0) & (Gf > Gb))[:, None, None]
    pull_bg = ((A - Pb[:, None, None]) - (G - Gb[:, None, None])) / gap
    pull_fg = ((Pf[:, None, None] - A) - (Gf[:, None, None] - G)) / gap
    mb, mf = bd & bg & okb, bd & fg & okb
    n = int(mb.sum() + mf.sum())
    bleed = int(((pull_bg > BLEED_X) & mb).sum() + ((pull_fg > BLEED_X) & mf).sum())
    return (sep.mean().item() if sep.numel() else float("nan")), (bleed / n if n > 0 else float("nan"))


DIP_NEAR, DIP_FAR = (3, 30), (30, 60)  # background bands outside a silhouette (px from the GT edge)
DIP_MAX = 1500


def edge_dip(p, g, seed=0):
    """AO-halo check (2026-12-13): does the prediction bend the background away from the camera right outside a
    silhouette? GTAO turns such a valley into a dark ring. For each sampled silhouette pixel (as in separation), on
    the background side within a 121x121 window:
        drop = (median(bg, 30-60 px) - median(bg, 3-30 px)) / (fg level - median(bg, 30-60 px))
    i.e. how far the near background sinks, as a fraction of the fg / bg gap. This ratio of differences is
    invariant to any scale + shift, so it needs no alignment; the GT's own drop is subtracted (a background that
    really recedes is not a dip). -> mean over samples of max(0, drop_pred - drop_gt) (0 = no halo), nan if none.
    (A drop relative to the background level is not shift-invariant and the GT drop is ~0 on flat walls, so the
    GT term is subtracted rather than divided.)"""
    import numpy as _np
    from scipy.ndimage import distance_transform_edt
    gi, v, ge = g["inv"], g["ve"], g.get("e_sep", g["e"])
    if "dip_dist" not in g:
        g["dip_dist"] = torch.from_numpy(distance_transform_edt(~ge.cpu().numpy()).astype(_np.float32)).to(gi.device)
    dist = g["dip_dist"]
    ys, xs = torch.nonzero(ge, as_tuple=True)
    if ys.numel() == 0:
        return float("nan")
    if ys.numel() > DIP_MAX:
        idx = torch.randperm(ys.numel(), generator=torch.Generator().manual_seed(seed))[:DIP_MAX].to(ys.device)
        ys, xs = ys[idx], xs[idx]
    Rr = DIP_FAR[1]
    o = torch.arange(-Rr, Rr + 1, device=gi.device)
    H, W = gi.shape
    out = []
    for i in range(0, ys.numel(), 250):
        y, x = ys[i:i + 250], xs[i:i + 250]
        ry, rx = y[:, None, None] + o[None, :, None], x[:, None, None] + o[None, None, :]
        inside = (ry >= 0) & (ry < H) & (rx >= 0) & (rx < W)
        yy, xx = ry.clamp(0, H - 1), rx.clamp(0, W - 1)
        G, P, V, D = gi[yy, xx].float(), p[yy, xx].float(), v[yy, xx] & inside, dist[yy, xx]
        c, cv = G[:, Rr - 2:Rr + 3, Rr - 2:Rr + 3], V[:, Rr - 2:Rr + 3, Rr - 2:Rr + 3]
        hi = torch.where(cv, c, torch.full_like(c, -1e30)).flatten(1).max(1).values
        lo = torch.where(cv, c, torch.full_like(c, 1e30)).flatten(1).min(1).values
        keep = (lo > 0) & (hi >= SEP_GAP * lo)
        if not keep.any():
            continue
        G, P, V, D, hi, lo = G[keep], P[keep], V[keep], D[keep], hi[keep], lo[keep]
        mid = ((hi + lo) / 2)[:, None, None]
        bg, fg = V & (G <= mid), V & (G > mid) & (D <= 2)
        near = bg & (D >= DIP_NEAR[0]) & (D < DIP_NEAR[1])
        far = bg & (D >= DIP_FAR[0]) & (D < DIP_FAR[1])

        def med(x, m):
            return torch.where(m, x, torch.full_like(x, float("nan"))).flatten(1).nanmedian(1).values

        ok = (near.flatten(1).sum(1) >= 20) & (far.flatten(1).sum(1) >= 20) & (fg.flatten(1).sum(1) >= 3)

        def drop(X):
            fl, nr, fgl = med(X, far), med(X, near), med(X, fg)
            gap = fgl - fl
            return (fl - nr) / torch.where(gap.abs() > 1e-12, gap, torch.full_like(gap, float("nan")))
        d = (drop(P) - drop(G))[ok]
        d = d[torch.isfinite(d)]
        if d.numel():
            out.append(d.clamp(min=0))
    if not out:
        return float("nan")
    return torch.cat(out).mean().item()


def hf(x, sigma=1.5):
    """High-frequency residual |x - gaussian(x)| (5x5 separable Gaussian, replicate padding)."""
    k = torch.exp(-torch.arange(-2, 3, device=x.device, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    y = F.pad(x[None, None].float(), (2, 2, 2, 2), mode="replicate")
    y = F.conv2d(F.conv2d(y, k.view(1, 1, 1, 5)), k.view(1, 1, 5, 1))[0, 0]
    return (x.float() - y).abs()


def interior_noise(al, g):
    """Noise inside objects (2026-12-11: 'noisier inside characters than v6'). Region: valid pixels >= 4 px from any
    GT depth edge on the near half of the frame (characters / props in front). Both values in % of the frame's GT
    inverse-depth 2..98 % range:
      inoise_gt  mean high-frequency energy of the GT itself there (dataset audit: GT noise / quantisation)
      inoise     mean high-frequency energy of the aligned prediction where the GT is smooth there (lower = better)
    -> (inoise, inoise_gt) or (nan, nan)."""
    gi, v, ge = g["inv"], g["ve"], g["e"]
    if "noise_reg" not in g:
        vv = gi[v].float()
        sub = vv[:: max(1, vv.numel() // 100000)]
        q = torch.quantile(sub, torch.tensor([0.02, 0.5, 0.98], device=gi.device))
        reg = v & ~dilate(ge, 4) & (g["mask_in"] if "mask_in" in g else (gi >= q[1]))  # character / near half
        rng = float((q[2] - q[0]).clamp(min=1e-12))
        hg = hf(gi) / rng
        g["noise_reg"] = (reg, rng, hg, reg & (hg < 0.002))
    reg, rng, hg, smooth = g["noise_reg"]
    if reg.sum() < 500 or smooth.sum() < 500:
        return float("nan"), float("nan")
    return (100 * (hf(al)[smooth] / rng).mean().item()), 100 * hg[reg].mean().item()


def _lstsq(x, t):
    # closed-form 1-D least squares t ~ s*x + b (float64); same solution as lstsq without its ~1 GB workspace
    x, t = x.double(), t.double()
    mx, mt = x.mean(), t.mean()
    var = ((x - mx) ** 2).sum()
    s = ((x - mx) * (t - mt)).sum() / var if var > 0 else torch.zeros_like(mx)
    return torch.stack([s, mt - s * mx])


def metrics(pinv, g):
    gi, gd, v, ve, ge, band = g["inv"], g["d"], g["v"], g["ve"], g["e"], g["band"]
    p, t = pinv[v].double(), gi[v].double()
    sol = _lstsq(p, t)
    al = (pinv.double() * sol[0] + sol[1]).float().clamp(min=float(t.min()) * 0.5)
    d = 1 / al
    rel = (d - gd).abs() / gd
    ratio = torch.maximum(d / gd, gd / d)
    out = {"absrel": rel[v].mean().item(), "d1": (ratio[v] < 1.25).float().mean().item()}
    out["absrel_edge"] = rel[band & v].mean().item() if (band & v).any() else float("nan")
    alu = (pinv.double() * sol[0] + sol[1]).float()  # unclamped: the local fit needs the prediction's own shape
    out["sep"], out["bleed"] = separation(alu, g, local=True)
    out["sep_global"], out["bleed_global"] = separation(al, g)  # pre-2026-12-13 definition (continuity)
    out["edge_dip"] = edge_dip(pinv, g)  # affine-invariant: the raw prediction
    out["inoise"], out["inoise_gt"] = interior_noise(al, g)
    pe = depth_edges(torch.log(d), ve) & ve
    if ge.sum() > 0 and pe.sum() > 0:
        prec = (pe & dilate(ge, 2)).sum().item() / pe.sum().item()
        rec = (ge & dilate(pe, 2)).sum().item() / ge.sum().item()
        f1 = 2 * prec * rec / (prec + rec + 1e-9)
    else:
        prec = rec = f1 = float("nan")
    out.update(eF1=f1, eP=prec, eR=rec)
    pd, td = (1 / pinv[v].clamp(min=1e-12)).double(), gd[v].double()
    s2 = _lstsq(pd, td)
    d2 = (pd * s2[0] + s2[1]).clamp(min=float(td.min()) * 0.5)
    out["absrel_D"] = ((d2 - td).abs() / td).mean().item()
    out["d1_D"] = (torch.maximum(d2 / td, td / d2) < 1.25).double().mean().item()
    # effects QA (GTAO / GI artifacts). tex: texture copying = mean |Laplacian| of the aligned inverse depth
    # relative to its value, x100, on pixels where engine depth is planar and the colour gradient is strong
    # (engine depth itself is < 2 there by construction); lower is better. sky: share of engine sky / far-plane
    # pixels predicted at least as far as the farthest 2 % of real geometry; higher is better.
    out["tex"] = out["sky"] = out["sky_rank"] = float("nan")
    if g.get("tex") is not None and g["tex"].sum() > 50:
        from .qa_masks import laplacian
        lap = laplacian(al[None])[0]
        out["tex"] = (100 * lap[g["tex"]].abs() / al[g["tex"]].clamp(min=1e-9)).mean().item()
    if g.get("sky") is not None and g["sky"].sum() > 50:
        ref = torch.quantile(gi[v].float()[:: max(1, int(v.sum()) // 100000)], 0.02)
        al_raw = pinv.double() * sol[0] + sol[1]  # unclamped: the clamp would hide sky predicted too near
        out["sky"] = (al_raw[g["sky"]] <= ref).double().mean().item()
        # ordering only, no affine fit: sky output at or below the 2 % quantile of the output on real geometry
        # (the affine version above is skewed when the model outputs ~0 on sky and the fit's shift is positive)
        pv = pinv[v].float()
        pref = torch.quantile(pv[:: max(1, pv.numel() // 100000)], 0.02)
        out["sky_rank"] = (pinv[g["sky"]] <= pref).double().mean().item()
    # d1 on a depth-capped range (2026-12-14 guard fix): palworld's within-25 % was < 20 % for every model because
    # the global inverse-depth fit collapses far terrain; refit on the nearest 75 % of valid pixels by GT depth
    out["d1_cap"] = float("nan")
    if v.sum() > 100:
        tv = gi[v].double()
        qn = torch.quantile(tv.float()[:: max(1, tv.numel() // 100000)], 0.25).double()
        nm = v & (gi.double() >= qn)
        if nm.sum() > 100:
            sc_ = _lstsq(pinv[nm].double(), gi[nm].double())
            an = (pinv[nm].double() * sc_[0] + sc_[1]).clamp(min=float(gi[nm].min()) * 0.5)
            rn = torch.maximum(gi[nm].double() / an, an / gi[nm].double())
            out["d1_cap"] = (rn < 1.25).double().mean().item()
    # range-robust metrics (palworld: inverse-depth range ~1e4, where the affine fit collapses far terrain onto
    # the shift). Power fit log(inv_gt) ~ g*log(pinv) + c on valid pixels; absrel_pow / logrmse of the depth it
    # implies; g = fitted exponent ("range flattening": larger = the prediction compresses the depth range more);
    # range = p99/p1 of the GT inverse depth.
    out.update(absrel_pow=float("nan"), logrmse=float("nan"), g=float("nan"), glog=float("nan"))
    ok = v & (pinv > 1e-6)
    tq = torch.quantile(t.float()[:: max(1, t.numel() // 100000)], torch.tensor([0.01, 0.99], device=t.device))
    out["range"] = (tq[1] / tq[0].clamp(min=1e-12)).item()
    if ok.sum() > 100:
        lp, lt = torch.log(pinv[ok].double()), torch.log(gi[ok].double())
        gc = _lstsq(lp, lt)
        lpred = gc[0] * lp + gc[1]
        dp, dg = torch.exp(-lpred), torch.exp(-lt)
        out["absrel_pow"] = ((dp - dg).abs() / dg).mean().item()
        out["logrmse"] = torch.sqrt(((lpred - lt) ** 2).mean()).item()
        out["g"] = gc[0].item()
        out["glog"] = abs(float(np.log(max(out["g"], 1e-6))))  # |log g|: 0 = engine depth range, either direction is an error
    return out


def summarize(per_frame):
    res = {}
    for k in KEYS:
        vals = np.array([f[k] for f in per_frame.values()], np.float64)
        res[k] = {"mean": float(np.nanmean(vals)), "median": float(np.nanmedian(vals))}
    return res


def frame_ids(root):
    return sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(root, "*.png"))
                  if os.path.exists(p[:-4] + "_invdepth.npy"))


def load_frame(root, fid, dev):
    rgb = torch.from_numpy(np.asarray(Image.open(os.path.join(root, fid + ".png")).convert("RGB")).copy()).to(dev).permute(2, 0, 1).float() / 255
    inv = torch.from_numpy(np.load(os.path.join(root, fid + "_invdepth.npy"))).to(dev)
    valid = torch.from_numpy(np.asarray(Image.open(os.path.join(root, fid + "_valid.png"))) > 0).to(dev)
    st = max(1, inv.shape[0] // EH)
    return rgb, inv[::st, ::st].contiguous(), valid[::st, ::st].contiguous()


def make_predictor(a, dev):
    """-> (name, fn(rgb (3,H,W) 0..1) -> inverse depth (h,w) torch)."""
    w, h = (int(v) for v in a.res.lower().split("x"))

    def prep(rgb):
        if a.resize == "cv2area":  # what the baseline benchmark did: uint8 image, cv2 INTER_AREA
            import cv2
            im = (rgb.permute(1, 2, 0) * 255 + 0.5).byte().cpu().numpy()
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
            x = torch.from_numpy(im).to(rgb.device).permute(2, 0, 1).float()[None] / 255
        else:
            x = F.interpolate(rgb[None], (h, w), mode="bilinear", antialias=True, align_corners=False)
        return normalize(x)

    if a.onnx:
        import onnxruntime as ort
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if a.ort_cuda else ["CPUExecutionProvider"]
        s = ort.InferenceSession(a.onnx, providers=prov)
        name_in, name_out = s.get_inputs()[0].name, s.get_outputs()[0].name

        def f(rgb):
            y = s.run([name_out], {name_in: prep(rgb).cpu().numpy().astype(np.float32)})[0]
            return torch.from_numpy(y.reshape(y.shape[-2:])).to(rgb.device)
        return os.path.basename(a.onnx), f
    if a.zoo == "moge3":  # the teacher at full resolution (MIT), SSR steps --refine
        if a.lora:
            from .moge_lora import load_lora_moge
            mg = load_lora_moge(a.lora, dev)
        else:
            from moge.model.v3 import MoGeModel
            mg = MoGeModel.from_pretrained("Ruicheng/moge-3-vitl").to(dev).eval()

        def f3(rgb):
            o = mg.infer(rgb, num_tokens=3600, refine_steps=a.refine, use_fp16=True, apply_mask=False)
            d = o["depth"].float()
            return torch.where(torch.isfinite(d) & (d > 0), 1 / d.clamp(min=1e-6), torch.zeros_like(d))
        return f"moge3-vitl{' + ' + a.lora if a.lora else ''} (SSR {a.refine}, full res)", f3
    if a.zoo:  # torch versions of the export_zoo wrappers (same graph as the ONNX files refraktd runs)
        from .export_zoo import load
        zm = load(a.zoo, 1200).to(dev).eval()

        @torch.inference_mode()
        def fz(rgb):
            return zm(prep(rgb)).reshape(h, w).float()
        return f"{a.zoo} (torch, {w}x{h})", fz
    from .student import Student, load_student
    if a.ckpt:
        m, _ = load_student(a.ckpt, dev)
        name = a.ckpt
    else:
        m = Student("da2s").to(dev).eval()
        name = "da2s (pretrained)"

    @torch.inference_mode()
    def f(rgb):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp and dev == "cuda"):
            return m(prep(rgb))[0].float()
    return name, f


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt")
    g.add_argument("--onnx")
    g.add_argument("--da2s", action="store_true", help="pretrained DA2-Small baseline")
    g.add_argument("--zoo", choices=("moge2-vits-normal", "da3-small", "moge3"), help="off-the-shelf model (moge3 = teacher, full res)")
    ap.add_argument("--refine", type=int, default=1, help="MoGe-3 SSR steps for --zoo moge3")
    ap.add_argument("--lora", help="moge_lora.py fine-tune to apply to --zoo moge3")
    ap.add_argument("--res", default="518x294", help="model input WxH (multiples of 14)")
    ap.add_argument("--resize", choices=("cv2area", "torch"), default="cv2area",
                    help="input downscale: cv2 INTER_AREA on uint8 (the baseline benchmark) or torch antialiased bilinear")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--maps", help="comma list: evaluate only meta.jsonl records of these maps (dataset dirs)")
    ap.add_argument("--ids-file", help="evaluate only these frame ids (e.g. the fence / thin-structure subset)")
    ap.add_argument("--json")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--ort-cuda", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = a.device
    ids = frame_ids(a.data)
    if a.ids_file:
        keep = {l.strip() for l in open(a.ids_file) if l.strip()}
        ids = [i for i in ids if i in keep]
    if a.maps:
        keep = set(a.maps.split(","))
        meta = [json.loads(l) for l in open(os.path.join(a.data, "meta.jsonl")) if l.strip()]
        sel = {r["id"] for r in meta if r.get("map") in keep}
        ids = [i for i in ids if i in sel]
    if a.limit:
        ids = ids[: a.limit]
    name, pred = make_predictor(a, dev)
    per, ms = {}, []
    for fid in ids:
        rgb, inv, valid = load_frame(a.data, fid, dev)
        t = time.perf_counter()
        p = pred(rgb)
        ms.append((time.perf_counter() - t) * 1e3)
        p = F.interpolate(p[None, None].float(), inv.shape, mode="bilinear", align_corners=False)[0, 0]
        per[fid] = metrics(p.clamp(min=1e-6), prepare_gt(inv, valid))
    s = summarize(per)
    print(f"{name}: {len(per)} frames at {a.res}, median call {np.median(ms):.1f} ms (unsynchronised, incl. resize)")
    for k in KEYS:
        print(f"  {k:12s} mean {s[k]['mean']:.4f}  median {s[k]['median']:.4f}")
    if a.json:
        json.dump({"model": name, "res": a.res, "summary": s, "per_frame": per}, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
