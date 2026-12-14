# SPDX-License-Identifier: MIT-0
"""Per-frame image metrics of an upscaled sequence against the native reference (docs/upscale.md).

All errors are in 8-bit levels unless named PSNR/SSIM/LPIPS.
  psnr, ssim (Y, Gaussian 11x11 sigma 1.5), lpips (AlexNet, lpips 0.1.4; lower = closer)
  sharp    mean |grad Y| of the output / of the reference on the reference's strongest 10 % edges
           (1 = as crisp as native, < 1 blurrier, > 1 over-sharpened)
  ring     mean overshoot past the reference's 3x3 min/max next to those edges (halos, ringing)
  hud_psnr, hud_sharp  the same inside the HUD (text, crosshair, bar), drawn at render res in the input
  flicker  excess temporal change: mean |O_t(p) - O_t-1(p + pan)| - the same for the reference,
           on background pixels with exact motion (static/pan/fg sequences)
  trail    (fg) mean |O - R| on pixels the fast foreground left in the last 6 frames (ghosting);
  trail_x  trail / the same method's error on the rest of the background
"""
import numpy as np
import torch
import torch.nn.functional as F


def _y(t):  # 1x3xHxW 0..1 -> 1x1xHxW
    return 0.299 * t[:, 0:1] + 0.587 * t[:, 1:2] + 0.114 * t[:, 2:3]


def _gauss(dev, size=11, sigma=1.5):
    x = torch.arange(size, device=dev, dtype=torch.float32) - size // 2
    g = torch.exp(-x * x / (2 * sigma * sigma))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def _sobel(y):
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=y.device, dtype=torch.float32)[None, None] / 8
    p = F.pad(y, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(p, kx)
    gy = F.conv2d(p, kx.transpose(2, 3))
    return torch.sqrt(gx * gx + gy * gy)


def _dilate(m, r):
    return F.max_pool2d(m.float(), 2 * r + 1, 1, r) > 0.5


class Scorer:
    def __init__(self, refs, meta, hud_native, trails=None, dev="cuda", lpips_model=None):
        """refs: list of HxWx3 uint8; hud_native: HxW bool; trails: list of HxW bool or None."""
        self.dev = dev
        self.meta = meta
        self.refs = refs
        self.lp = lpips_model
        h, w = refs[0].shape[:2]
        self.g = _gauss(dev)
        hud = torch.from_numpy(hud_native).to(dev)[None, None]
        self.hud = _dilate(hud, 2)
        self.hud_far = _dilate(hud, 6)
        border = torch.zeros_like(self.hud)
        border[..., 6:-6, 6:-6] = True
        self.inner = border & ~self.hud_far
        self.trails = trails
        self.prev_out = None
        self.prev_ref = None
        self.pan = tuple(meta.get("pan", (0, 0)))
        self.kind = meta["kind"]
        self.r = 110
        self.centers = meta.get("fg_centers") or []

    def t(self, a):
        return torch.from_numpy(a).to(self.dev).float().permute(2, 0, 1)[None] / 255

    def ssim(self, a, b):
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        g = self.g
        mu_a, mu_b = F.conv2d(a, g, padding=5), F.conv2d(b, g, padding=5)
        saa = F.conv2d(a * a, g, padding=5) - mu_a ** 2
        sbb = F.conv2d(b * b, g, padding=5) - mu_b ** 2
        sab = F.conv2d(a * b, g, padding=5) - mu_a * mu_b
        s = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
        return s[..., 5:-5, 5:-5].mean().item()

    def disc(self, t, grow=6):
        h, w = self.refs[0].shape[:2]
        yy, xx = torch.meshgrid(torch.arange(h, device=self.dev), torch.arange(w, device=self.dev), indexing="ij")
        c = self.centers[t]
        return (((xx - c[0]) ** 2 + (yy - c[1]) ** 2) <= (self.r + grow) ** 2)[None, None]

    def frame(self, i, out_np):
        o, r = self.t(out_np), self.t(self.refs[i])
        res = {}
        mse = ((o - r) ** 2).mean().item()
        res["psnr"] = 10 * np.log10(1.0 / max(mse, 1e-12))
        yo, yr = _y(o), _y(r)
        res["ssim"] = self.ssim(yo, yr)
        if self.lp is not None:
            with torch.no_grad():
                res["lpips"] = self.lp(o * 2 - 1, r * 2 - 1).item()
        go, gr = _sobel(yo), _sobel(yr)
        valid = self.inner
        if self.kind == "fg":
            valid = valid & ~self.disc(i, 3)
        thr = torch.quantile(gr[valid][::7], 0.9)
        e = valid & (gr >= thr)
        res["sharp"] = (go[e].mean() / gr[e].mean().clamp(min=1e-6)).item()
        mx = F.max_pool2d(r, 3, 1, 1)
        mn = -F.max_pool2d(-r, 3, 1, 1)
        over = (o - mx).clamp(min=0) + (mn - o).clamp(min=0)
        ring_m = _dilate(e, 1).expand_as(over)
        res["ring"] = over[ring_m].mean().item() * 255
        hm = self.hud.expand_as(o)
        hmse = ((o - r) ** 2)[hm].mean().item()
        res["hud_psnr"] = 10 * np.log10(1.0 / max(hmse, 1e-12))
        hthr = torch.quantile(gr[self.hud], 0.7)
        he = self.hud & (gr >= hthr)
        res["hud_sharp"] = (go[he].mean() / gr[he].mean().clamp(min=1e-6)).item()
        if self.kind in ("static", "pan", "fg") and self.prev_out is not None:
            dx, dy = self.pan
            h, w = o.shape[2:]
            # O_t(p) vs O_t-1(p + d): crop so both index ranges are valid
            a = o[..., 0:h - dy, 0:w - dx]
            b = self.prev_out[..., dy:h, dx:w]
            ra = r[..., 0:h - dy, 0:w - dx]
            rb = self.prev_ref[..., dy:h, dx:w]
            m = self.inner[..., 0:h - dy, 0:w - dx]
            if self.kind == "fg":
                m = m & ~self.disc(i, 8)[..., 0:h - dy, 0:w - dx] & ~self.disc(i - 1, 8)[..., dy:h, dx:w]
            m3 = m.expand_as(a)
            res["flicker"] = ((a - b).abs()[m3].mean() - (ra - rb).abs()[m3].mean()).item() * 255
        if self.kind == "fg" and self.trails is not None and i > 0:
            tr = torch.from_numpy(self.trails[i]).to(self.dev)[None, None] & self.inner
            rest = self.inner & ~tr & ~self.disc(i, 8)
            err = (o - r).abs().mean(1, keepdim=True)
            if tr.any():
                res["trail"] = err[tr].mean().item() * 255
                res["trail_x"] = res["trail"] / max(err[rest].mean().item() * 255, 1e-6)
        self.prev_out, self.prev_ref = o, r
        return res
