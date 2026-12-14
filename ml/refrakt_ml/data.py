# SPDX-License-Identifier: MIT-0
"""Training dataset: real engine depth (primary) + teacher labels on the pixels real depth can't cover."""
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_meta(root):
    p = os.path.join(root, "meta.jsonl")
    recs = [json.loads(l) for l in open(p) if l.strip()]
    for r in recs:
        r["_root"] = root
        r.setdefault("game", os.path.basename(os.path.normpath(root)))
        r.setdefault("map", r.get("session"))
    return recs


def split_groups(recs, holdout):
    """Split by game AND map: a record goes to eval when its game, 'game/map' or map is listed in holdout."""
    tr, ev = [], []
    for r in recs:
        keys = {str(r.get("game")), f"{r.get('game')}/{r.get('map')}", str(r.get("map"))}
        (ev if keys & set(holdout) else tr).append(r)
    return tr, ev


def _resize(x, h, w, mode):
    if mode == "nearest":
        return F.interpolate(x[None], (h, w), mode="nearest")[0]
    return F.interpolate(x[None], (h, w), mode="bilinear", antialias=True, align_corners=False)[0]


def load_sample(r, res_h=None, teacher_weight=0.5, use_teacher=True):
    """-> dict rgb (3,H,W) 0..1, target (H,W), weight (H,W), has_real (bool). Optional downscale to res_h."""
    stem = os.path.join(r["_root"], r["id"])
    from .sample_io import read_invdepth, read_rgb
    rgb = torch.from_numpy(read_rgb(stem).copy()).permute(2, 0, 1).float() / 255
    H, W = rgb.shape[1:]
    target = torch.zeros(H, W)
    weight = torch.zeros(H, W)
    has_real = False
    inv = read_invdepth(stem)
    if inv is not None:
        gt = torch.from_numpy(inv)
        v = torch.from_numpy(np.array(Image.open(stem + "_valid.png")) > 0) & (gt > 0)
        target = torch.where(v, gt, target)
        weight = v.float()
        has_real = bool(v.any())
    if use_teacher and os.path.exists(stem + "_teacher.npy"):
        t = torch.from_numpy(np.load(stem + "_teacher.npy", mmap_mode="r").astype(np.float32))
        tw = torch.from_numpy(np.array(Image.open(stem + "_tweight.png"))).float() / 255
        fill = weight <= 0
        target = torch.where(fill, t, target)
        weight = torch.where(fill, tw * (teacher_weight if has_real else 1.0), weight)
    from .vfx_mask import VFX_SETS, extra_invalid
    if os.path.basename(os.path.normpath(r["_root"])) in VFX_SETS and has_real:  # hit VFX (not in depth), far clamp
        vm = extra_invalid((rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8), gt.numpy())
        weight = torch.where(torch.from_numpy(vm), torch.zeros_like(weight), weight)
        target = torch.where(torch.from_numpy(vm), torch.zeros_like(target), target)
    from .qa_masks import hud_mask
    hm = hud_mask(r["_root"], H, W)
    if hm is not None:
        m = torch.from_numpy(hm)
        weight = torch.where(m, torch.zeros_like(weight), weight)
    if res_h and res_h < H:
        h, w = res_h, round(W * res_h / H)
        rgb = _resize(rgb, h, w, "bilinear")
        tw_ = torch.stack([target * (weight > 0), (weight > 0).float(), weight])
        tw_ = _resize(tw_, h, w, "bilinear")
        cover = tw_[1]
        target = torch.where(cover > 0.99, tw_[0] / cover.clamp(min=1e-6), torch.zeros_like(cover))
        weight = torch.where(cover > 0.99, tw_[2] / cover.clamp(min=1e-6), torch.zeros_like(cover))
    return {"rgb": rgb, "target": target, "weight": weight, "has_real": has_real}


MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def normalize(rgb):
    return (rgb - MEAN.to(rgb.device)) / STD.to(rgb.device)


def jitter(rgb, g):
    """Photometric augmentation (brightness/contrast/saturation/noise), generator g."""
    b = 1 + (torch.rand(1, generator=g).item() - 0.5) * 0.3
    c = 1 + (torch.rand(1, generator=g).item() - 0.5) * 0.3
    m = rgb.mean()
    x = (rgb - m) * c + m
    x = x * b
    gray = x.mean(0, keepdim=True)
    s = 1 + (torch.rand(1, generator=g).item() - 0.5) * 0.4
    x = gray + (x - gray) * s
    x = x + torch.randn(x.shape, generator=g) * 0.01
    return x.clamp(0, 1)


class DepthSet(torch.utils.data.Dataset):
    """Random crops of (h, w) (multiples of 14) at a random scale; each item also carries a second view:
    the previous frame (same crop) when the record has 'prev', else a shifted + re-jittered copy."""

    def __init__(self, recs, h=294, w=518, cache_res=540, max_shift=16, teacher_weight=0.5, epoch_len=None, seed=0):
        self.recs = recs
        self.by_id = {(r["_root"], r["id"]): r for r in recs}
        self.h, self.w, self.cache_res, self.P = h, w, cache_res, max_shift
        self.tw = teacher_weight
        self.cache = {}
        self.epoch_len = epoch_len or len(recs)
        self.seed = seed

    def __len__(self):
        return self.epoch_len

    def _get(self, r):
        k = (r["_root"], r["id"])
        if k not in self.cache:  # compact cache (uint8 colour, fp16 target/weight): ~3.5 MB per 960x540 sample
            s = load_sample(r, self.cache_res, self.tw)
            self.cache[k] = {"rgb": (s["rgb"] * 255 + 0.5).clamp(0, 255).byte(), "target": s["target"].half(),
                             "weight": s["weight"].half()}
        c = self.cache[k]
        return {"rgb": c["rgb"].float() / 255, "target": c["target"].float(), "weight": c["weight"].float()}

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(self.seed * 1000003 + i * 7919 + random.randint(0, 1 << 30))
        r = self.recs[i % len(self.recs)]
        s = self._get(r)
        H, W = s["rgb"].shape[1:]
        P = self.P
        need_h, need_w = self.h + P, self.w + P
        lo = max(need_h / H, need_w / W)
        scale = lo + (1.0 - lo) * torch.rand(1, generator=g).item() if lo < 1 else lo  # in [lo, 1]
        sh, sw = max(need_h, round(H * scale)), max(need_w, round(W * scale))
        rgb = _resize(s["rgb"], sh, sw, "bilinear") if (sh, sw) != (H, W) else s["rgb"]
        tw_ = torch.stack([s["target"], s["weight"]])
        tw_ = _resize(tw_, sh, sw, "nearest") if (sh, sw) != (H, W) else tw_
        y0 = int(torch.randint(0, sh - need_h + 1, (1,), generator=g))
        x0 = int(torch.randint(0, sw - need_w + 1, (1,), generator=g))
        big = rgb[:, y0:y0 + need_h, x0:x0 + need_w]
        tgt = tw_[:, y0:y0 + self.h, x0:x0 + self.w]
        flip = torch.rand(1, generator=g).item() < 0.5
        prev = self.by_id.get((r["_root"], r.get("prev"))) if r.get("prev") else None
        if prev is not None:
            p = self._get(prev)
            prgb = _resize(p["rgb"], sh, sw, "bilinear") if (sh, sw) != tuple(p["rgb"].shape[1:]) else p["rgb"]
            a = big[:, : self.h, : self.w]
            b = prgb[:, y0:y0 + self.h, x0:x0 + self.w]
            mode, dx, dy = 1, 0, 0
        else:
            dx = int(torch.randint(0, P + 1, (1,), generator=g))
            dy = int(torch.randint(0, P + 1, (1,), generator=g))
            a = big[:, : self.h, : self.w]
            b = big[:, dy:dy + self.h, dx:dx + self.w]
            mode = 0
        a_j = jitter(a, g)
        b_j = jitter(b, g) if mode == 0 else b
        if flip:  # mirroring inverts the shift direction: flipped synthetic pairs become pure photometric pairs
            a_j, b_j, tgt = a_j.flip(-1), b_j.flip(-1), tgt.flip(-1)
            a, b = a.flip(-1), b.flip(-1)
            if mode == 0:
                b, dx, dy = a, 0, 0
                b_j = jitter(a, g)
        return {"img": a_j, "img_b": b_j, "raw": a, "raw_b": b, "target": tgt[0], "weight": tgt[1],
                "mode": mode, "dx": dx, "dy": dy}
