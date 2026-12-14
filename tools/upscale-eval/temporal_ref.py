# SPDX-License-Identifier: MIT-0
"""FSR2-style temporal upscaler WITHOUT camera jitter, as a PyTorch reference (not AMD's code), to
answer "does accumulating frames with our motion beat a spatial upscaler in post mode?".

Per output frame (all at output res, colour in sRGB-encoded 0..1 as gamescope's layer):
  1. current frame: Lanczos-2 reconstruction from the 4x4 render-res taps; per-pixel sample weight
     = Lanczos weight of the nearest render-res sample (high where a sample lands on the pixel);
  2. history: Catmull-Rom sample at p + motion (motion: render-res px current -> previous, scaled;
     with depth, taken from the nearest-depth pixel of the 3x3, FSR2's dilation);
  3. history rectified to the 3x3 render-res neighbourhood (YCoCg min/max box) of the current frame;
  4. blend: alpha = w / (n + w), n = accumulated weight (capped at `max_n`); reset where the history
     falls off screen, where depth says disocclusion, and (estimated motion) by a photometric check
     of the render-res frames;
  5. HUD mask (render res, the hud_mask provider's job): current frame only, history reset;
  6. RCAS (FSR 1, 0.2 stops like gamescope's default) on the output; the history stays unsharpened.
"""
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def lanczos2(x):
    x = x.abs()
    out = torch.where(x < 1e-6, torch.ones_like(x),
                      torch.sin(math.pi * x) * torch.sin(math.pi * x / 2) / (math.pi * math.pi * x * x / 2))
    return torch.where(x < 2, out, torch.zeros_like(x))


def to_ycocg(c):
    r, g, b = c[:, 0:1], c[:, 1:2], c[:, 2:3]
    return torch.cat([0.25 * r + 0.5 * g + 0.25 * b, 0.5 * r - 0.5 * b, -0.25 * r + 0.5 * g - 0.25 * b], 1)


def from_ycocg(c):
    y, co, cg = c[:, 0:1], c[:, 1:2], c[:, 2:3]
    return torch.cat([y + co - cg, y + cg, y - co - cg], 1)


class Grid:
    """Output-pixel -> render-res sample geometry for one (in, out) size pair."""

    def __init__(self, hin, win, hout, wout, dev):
        sy, sx = hin / hout, win / wout
        ys = (torch.arange(hout, device=dev, dtype=torch.float32) + 0.5) * sy - 0.5
        xs = (torch.arange(wout, device=dev, dtype=torch.float32) + 0.5) * sx - 0.5
        self.cy, self.cx = torch.meshgrid(ys, xs, indexing="ij")          # render-res coords
        self.by, self.bx = torch.floor(self.cy).long(), torch.floor(self.cx).long()
        self.fy, self.fx = self.cy - self.by, self.cx - self.bx
        self.hin, self.win, self.hout, self.wout = hin, win, hout, wout
        self.ny = torch.round(self.cy).long().clamp(0, hin - 1)          # nearest sample
        self.nx = torch.round(self.cx).long().clamp(0, win - 1)
        d = torch.sqrt((self.cy - torch.round(self.cy)) ** 2 + (self.cx - torch.round(self.cx)) ** 2)
        self.w_near = lanczos2(d)                                          # 1 when a sample is on the pixel

    def gather(self, img, oy, ox):
        """img 1xCxhxw -> 1xCxHxW taps at base + (oy, ox)."""
        y = (self.by + oy).clamp(0, self.hin - 1)
        x = (self.bx + ox).clamp(0, self.win - 1)
        return img[:, :, y, x]

    def lanczos_up(self, img):
        acc = 0
        wsum = 0
        for oy in (-1, 0, 1, 2):
            wy = lanczos2(self.fy - oy)
            for ox in (-1, 0, 1, 2):
                w = wy * lanczos2(self.fx - ox)
                acc = acc + w * self.gather(img, oy, ox)
                wsum = wsum + w
        return acc / wsum

    def nearest(self, img):
        return img[:, :, self.ny, self.nx]


def neighbourhood(img_lo, grid):
    """3x3 render-res min/max in YCoCg around each output pixel's nearest sample."""
    y = to_ycocg(img_lo)
    mn = -F.max_pool2d(-F.pad(y, (1, 1, 1, 1), mode="replicate"), 3, 1)
    mx = F.max_pool2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), 3, 1)
    return grid.nearest(mn), grid.nearest(mx)


def sample_bicubic(img, flow_hi):
    """img 1xCxHxW at p + flow (px, output res); also returns 'off screen'."""
    _, _, h, w = img.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=img.device, dtype=torch.float32),
                            torch.arange(w, device=img.device, dtype=torch.float32), indexing="ij")
    px, py = xs + flow_hi[0], ys + flow_hi[1]
    off = (px < -0.5) | (px > w - 0.5) | (py < -0.5) | (py > h - 0.5)
    gx = (px + 0.5) / w * 2 - 1
    gy = (py + 0.5) / h * 2 - 1
    g = torch.stack([gx, gy], -1)[None]
    out = F.grid_sample(img, g, mode="bicubic", padding_mode="border", align_corners=False)
    return out, off


def rcas(img, stops=0.2):
    """FSR 1 RCAS (ffx_fsr1.h FsrRcasF, no denoise) on 1x3xHxW sRGB-encoded 0..1."""
    p = F.pad(img, (1, 1, 1, 1), mode="replicate")
    b, d, e, f, h = p[:, :, :-2, 1:-1], p[:, :, 1:-1, :-2], img, p[:, :, 1:-1, 2:], p[:, :, 2:, 1:-1]
    mn4 = torch.minimum(torch.minimum(b, d), torch.minimum(f, h))
    mx4 = torch.maximum(torch.maximum(b, d), torch.maximum(f, h))
    peak_c = (1.0, -4.0)
    hit_min = torch.minimum(mn4, e) / (4.0 * mx4 + 1e-8)
    hit_max = (peak_c[0] - torch.maximum(mx4, e)) / (4.0 * mn4 + peak_c[1] - 1e-8)
    lobe_rgb = torch.maximum(-hit_min, hit_max)
    lobe = torch.amax(lobe_rgb, 1, keepdim=True).clamp(-(0.25 - 1.0 / 16.0), 0.0) * (2.0 ** -stops)
    out = (lobe * (b + d + h + f) + e) / (4.0 * lobe + 1.0)
    return out.clamp(0, 1)


class TemporalUpscaler:
    def __init__(self, hin, win, hout, wout, dev="cuda", max_n=12.0, photometric=False, sharpen=0.2):
        self.g = Grid(hin, win, hout, wout, dev)
        self.dev = dev
        self.max_n = max_n
        self.photometric = photometric
        self.sharpen = sharpen
        self.hist = None
        self.n = None
        self.prev_lo = None
        self.prev_depth = None
        self.scale = (wout / win, hout / hin)

    def step(self, lo, flow_lo=None, hud_lo=None, depth_lo=None):
        """lo: HxWx3 uint8 (render res); flow_lo: HxWx2 cur->prev render px or None (= zero);
        hud_lo: HxW bool or None; depth_lo: HxW inverse depth or None. Returns output HxWx3 uint8."""
        g = self.g
        cur_lo = torch.from_numpy(lo).to(self.dev).float().permute(2, 0, 1)[None] / 255
        cur = g.lanczos_up(cur_lo).clamp(0, 1)
        w = g.w_near[None, None]
        if flow_lo is None:
            flow_lo = np.zeros(lo.shape[:2] + (2,), np.float32)
        fl = torch.from_numpy(np.ascontiguousarray(flow_lo, np.float32)).to(self.dev).permute(2, 0, 1)[None]
        dep = None
        if depth_lo is not None:
            dep = torch.from_numpy(np.ascontiguousarray(depth_lo, np.float32)).to(self.dev)[None, None]
            # FSR2 dilation: motion of the nearest (largest inverse depth) pixel of the 3x3
            dp = F.pad(dep, (1, 1, 1, 1), mode="replicate")
            fp = F.pad(fl, (1, 1, 1, 1), mode="replicate")
            best, bfl = dep.clone(), fl.clone()
            for oy in range(3):
                for ox in range(3):
                    d = dp[:, :, oy:oy + dep.shape[2], ox:ox + dep.shape[3]]
                    f = fp[:, :, oy:oy + dep.shape[2], ox:ox + dep.shape[3]]
                    m = d > best
                    best = torch.where(m, d, best)
                    bfl = torch.where(m, f, bfl)
            fl = bfl
        if self.hist is None:
            out = cur
            n = w.clone()
        else:
            flow_hi = g.nearest(fl)[0] * torch.tensor(self.scale, device=self.dev).view(2, 1, 1)
            hist, off = sample_bicubic(self.hist, flow_hi)
            nh, _ = sample_bicubic(self.n, flow_hi)
            mn, mx = neighbourhood(cur_lo, g)
            hy = to_ycocg(hist)
            hist = from_ycocg(torch.minimum(torch.maximum(hy, mn), mx)).clamp(0, 1)
            nh = nh.clamp(0, self.max_n)
            reset = off[None, None]
            if dep is not None and self.prev_depth is not None:
                # disocclusion: the previous depth at the reprojected point is nearer than now
                pd, _ = sample_bicubic(self.prev_depth, fl[0])
                reset = reset | g.nearest((pd - dep) > 0.08 * torch.maximum(dep, pd).clamp(min=1e-3))
            if self.photometric and self.prev_lo is not None:
                pw, _ = sample_bicubic(self.prev_lo, fl[0])
                err = (to_ycocg(pw)[:, :1] - to_ycocg(cur_lo)[:, :1]).abs()
                conf = torch.exp(-err / 0.04)
                nh = nh * g.nearest(conf)
            nh = torch.where(reset, torch.zeros_like(nh), nh)
            alpha = w / (nh + w)
            out = hist + (cur - hist) * alpha
            n = (nh + w).clamp(max=self.max_n)
        if hud_lo is not None:
            hm = torch.from_numpy(hud_lo.astype(np.float32)).to(self.dev)[None, None]
            hm = g.nearest(hm) > 0.5
            out = torch.where(hm, cur, out)
            n = torch.where(hm, torch.zeros_like(n), n)
        self.hist, self.n, self.prev_lo, self.prev_depth = out, n, cur_lo, dep
        res = rcas(out, self.sharpen) if self.sharpen is not None else out
        return (res[0].permute(1, 2, 0).clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()


def dis_flow(cur, prev, preset=cv2.DISOPTICAL_FLOW_PRESET_MEDIUM):
    """Estimated motion stand-in (refrakt's compute/NVOF flow quality class): DIS on render-res
    luma, current -> previous px."""
    d = cv2.DISOpticalFlow_create(preset)
    a = cv2.cvtColor(cur, cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY)
    return d.calc(a, b, None)
