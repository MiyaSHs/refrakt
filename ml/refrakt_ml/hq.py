# SPDX-License-Identifier: MIT-0
"""refrakt-depth-hq: non-realtime, maximum-quality depth with pixel-exact occlusion boundaries (for 2D->3D
parallax layering, where depth bleeding across silhouettes is the main failure).

Pipeline: coarse depth (MoGe-3 ViT-L by default, or any relative inverse depth) + full-resolution RGB ->
EDGE REFINER -> refined inverse depth with hard steps at the true silhouettes + an occlusion-boundary map.

Refiner: U-Net (timm ResNet-34 encoder, Apache-2.0 weights, 4-channel input: RGB + normalised coarse log inverse
depth) predicting (a) a displacement field d: refined(p) = coarse(p + d(p)) + r(p), i.e. each pixel near an edge
re-samples the coarse depth from its own side of the boundary, so steps stay hard instead of smeared
(Ramamonjisoa et al., CVPR 2020), (b) a small residual r, (c) occlusion-boundary logits.

Training (engine depth only = exact silhouettes): native-resolution crops; coarse input drawn from our real-time
student on the whole frame (upsampled), the stored MoGe-3/DA3 teacher label, or synthetically degraded GT
(downsampled, blurred, edge-smeared, noisy). Losses: SSI L1 + gradient matching + edge band (losses.py),
occlusion-boundary BCE, flying-pixel loss (pixels at a GT edge must take the foreground or the background value,
not one in between).

    python -m refrakt_ml.hq train --out ~/.cache/refrakt/train-multi/hq [--minutes N] [--resume RUN/hq.pt]
    python -m refrakt_ml.hq eval --ckpt RUN/hq.pt [--coarse moge3|student|none] [--max-frames 60]
    python -m refrakt_ml.hq infer IMAGE [IMAGE...] --ckpt hq.pt --out DIR   # depth .npy/.png + edges .png

Metrics (eval, full resolution, held-out splits): AbsRel / delta1 (affine fit in inverse depth), depth-edge F1 at
1 px and 2 px tolerance, flying-pixel share, depth boundary error DBE accuracy / completeness (iBims-1 style:
mean distance in px from predicted to GT edges and back, truncated at 10 px).
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .align import fit_affine
from .data import normalize
from .losses import _maxpool, _scale, edge_band, edge_loss, gradient_loss, ssi_loss

HOME = os.path.expanduser("~")
DATASETS = os.path.join(HOME, ".cache/refrakt/datasets")


# ---- model ------------------------------------------------------------------------------------------------

def norm_coarse(c, valid=None, stats=False):
    """Relative inverse depth -> robustly normalised log inverse depth (median 0, MAD 1) per image. (B,H,W)
    (+ (med, mad) of shape (B,) with stats=True: inverse depth = exp(x * mad + med))."""
    lc = torch.log(c.float().clamp(min=1e-6))
    out, meds, mads = [], [], []
    for i in range(lc.shape[0]):
        v = lc[i][(c[i] > 0) if valid is None else valid[i]]
        if v.numel() < 16:
            v = lc[i].flatten()
        if v.numel() > 200000:
            v = v[torch.randint(0, v.numel(), (200000,), device=v.device)]
        med = v.median()
        mad = (v - med).abs().median().clamp(min=1e-3)
        out.append((lc[i] - med) / mad)
        meds.append(med)
        mads.append(mad)
    x = torch.stack(out).clamp(-20, 20)
    return (x, torch.stack(meds), torch.stack(mads)) if stats else x


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(cin + cskip, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
                               nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.c(torch.cat([x, skip], 1))


class Refiner(nn.Module):
    """(rgb 0..1 (B,3,H,W), coarse normalised log-inv-depth (B,H,W)) -> refined (B,H,W) in the same space,
    boundary logits (B,H,W), displacement (B,2,H,W) in px."""

    def __init__(self, encoder="resnet34.a1_in1k", pretrained=True, max_disp=24.0):
        super().__init__()
        import timm
        self.enc = timm.create_model(encoder, pretrained=pretrained, features_only=True, in_chans=4)
        chs = self.enc.feature_info.channels()  # strides 2,4,8,16,32
        self.stem = nn.Sequential(nn.Conv2d(4, 32, 3, padding=1), nn.ReLU(True), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(True))
        d = [256, 128, 96, 64, 48]
        self.up4 = Up(chs[4], chs[3], d[0])
        self.up3 = Up(d[0], chs[2], d[1])
        self.up2 = Up(d[1], chs[1], d[2])
        self.up1 = Up(d[2], chs[0], d[3])
        self.up0 = Up(d[3], 32, d[4])
        self.head = nn.Conv2d(d[4], 4, 3, padding=1)  # dx, dy, residual, boundary
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.max_disp = max_disp

    def forward(self, rgb, coarse):
        B, _, H, W = rgb.shape
        x = torch.cat([normalize(rgb), (coarse / 4)[:, None]], 1)
        ph, pw = (-H) % 32, (-W) % 32
        xp = F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x
        f = self.enc(xp)
        y = self.up4(f[4], f[3])
        y = self.up3(y, f[2])
        y = self.up2(y, f[1])
        y = self.up1(y, f[0])
        y = self.up0(y, self.stem(xp))
        o = self.head(y)[:, :, :H, :W]
        disp = torch.tanh(o[:, :2]) * self.max_disp
        gy, gx = torch.meshgrid(torch.arange(H, device=rgb.device, dtype=torch.float32),
                                torch.arange(W, device=rgb.device, dtype=torch.float32), indexing="ij")
        sx = (gx[None] + disp[:, 0]) / max(W - 1, 1) * 2 - 1
        sy = (gy[None] + disp[:, 1]) / max(H - 1, 1) * 2 - 1
        warped = F.grid_sample(coarse[:, None].float(), torch.stack([sx, sy], -1), mode="bilinear",
                               padding_mode="border", align_corners=True)[:, 0]
        return warped + 0.5 * torch.tanh(o[:, 2]), o[:, 3], disp


# ---- data -------------------------------------------------------------------------------------------------

def degrade_gt(inv, valid, g):
    """Synthetic coarse depth from GT inverse depth: low-res, blurred, edges smeared, noise, global warp."""
    H, W = inv.shape
    t = torch.where(valid, inv, torch.zeros_like(inv))
    # fill invalid with a blurred version so the coarse map is dense
    f = g.uniform(0.08, 0.3)
    small = F.interpolate(t[None, None], scale_factor=f, mode="area")
    cov = F.interpolate(valid.float()[None, None], scale_factor=f, mode="area")
    small = small / cov.clamp(min=1e-3)
    k = g.choice([3, 5, 7])
    small = F.avg_pool2d(F.pad(small, (k // 2,) * 4, mode="replicate"), k, 1)
    c = F.interpolate(small, (H, W), mode="bilinear", align_corners=False)[0, 0]
    mval = float(t[valid].mean()) if valid.any() else float(c.mean())
    c = c * (1 + 0.05 * torch.randn(1).item()) + 0.02 * mval * torch.randn(H // 32 + 1, W // 32 + 1).repeat_interleave(32, 0).repeat_interleave(32, 1)[:H, :W]
    return c.clamp(min=1e-6)


class HQSet(torch.utils.data.Dataset):
    """Native-resolution crops of frames with engine depth. Returns rgb crop, GT, valid, teacher crop (or 0),
    the full frame at the student's input size (for an on-the-fly coarse prediction) and the crop box."""

    def __init__(self, recs, crop=448, student_hw=(294, 518), n=4000):
        self.recs, self.crop, self.shw, self.n = recs, crop, student_hw, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        for k in range(20):  # files can vanish while capture rewrites a dataset
            try:
                return self._item(self.recs[(i + k * 7919) % len(self.recs)])
            except (OSError, ValueError) as e:
                print(f"skip: {e}", flush=True)
        raise RuntimeError("20 unreadable samples in a row")

    def _item(self, r):
        g = random.Random()
        stem = os.path.join(r["_root"], r["id"])
        rgb = torch.from_numpy(np.asarray(Image.open(stem + ".png").convert("RGB")).copy()).permute(2, 0, 1).float() / 255
        inv = torch.from_numpy(np.load(stem + "_invdepth.npy", mmap_mode="r").astype(np.float32))
        valid = torch.from_numpy(np.asarray(Image.open(stem + "_valid.png")) > 0) & (inv > 0)
        H, W = inv.shape
        from .vfx_mask import VFX_SETS, extra_invalid
        if os.path.basename(os.path.normpath(r["_root"])) in VFX_SETS:
            valid &= ~torch.from_numpy(extra_invalid(np.asarray(Image.open(stem + ".png").convert("RGB")), inv.numpy()))
        from .qa_masks import hud_mask
        hm = hud_mask(r["_root"], H, W)
        if hm is not None:
            valid &= ~torch.from_numpy(hm)
        teacher = torch.zeros_like(inv)
        if os.path.exists(stem + "_teacher.npy"):
            t = torch.from_numpy(np.load(stem + "_teacher.npy", mmap_mode="r").astype(np.float32))
            if t.shape == inv.shape:
                teacher = t
        if rgb.shape[1:] != inv.shape:
            rgb = F.interpolate(rgb[None], (H, W), mode="bilinear", align_corners=False)[0]
        small = F.interpolate(rgb[None], self.shw, mode="bilinear", antialias=True, align_corners=False)[0]
        c = min(self.crop, H, W)
        for _ in range(10):  # prefer crops with depth edges
            y0, x0 = g.randint(0, H - c), g.randint(0, W - c)
            v = valid[y0:y0 + c, x0:x0 + c]
            if v.float().mean() > 0.5:
                break
        sl = (slice(y0, y0 + c), slice(x0, x0 + c))
        flip = g.random() < 0.5
        out = {"rgb": rgb[:, sl[0], sl[1]], "gt": inv[sl], "valid": v, "teacher": teacher[sl], "small": small,
               "box": torch.tensor([y0, x0, c, H, W]), "synth": degrade_gt(inv, valid, g)[sl]}
        if flip:
            for k in ("rgb", "gt", "valid", "teacher", "synth"):
                out[k] = out[k].flip(-1)
            out["small"] = out["small"].flip(-1)
            out["box"] = torch.tensor([y0, W - x0 - c, c, H, W])
        # mild photometric jitter
        out["rgb"] = (out["rgb"] * g.uniform(0.85, 1.15) + g.uniform(-0.05, 0.05)).clamp(0, 1)
        return out


# ---- losses / metrics ---------------------------------------------------------------------------------------

def gt_edges(inv, valid, thr=0.06):
    """Occlusion boundaries: |log inv| step between neighbours > thr, both valid. -> (B,H,W) float, at the
    pixel on each side of the step."""
    lt = torch.log(inv.clamp(min=1e-6))
    v = valid.float()
    e = torch.zeros_like(lt)
    dx = ((lt[:, :, 1:] - lt[:, :, :-1]).abs() > thr).float() * v[:, :, 1:] * v[:, :, :-1]
    dy = ((lt[:, 1:, :] - lt[:, :-1, :]).abs() > thr).float() * v[:, 1:, :] * v[:, :-1, :]
    e[:, :, 1:] = torch.maximum(e[:, :, 1:], dx)
    e[:, :, :-1] = torch.maximum(e[:, :, :-1], dx)
    e[:, 1:, :] = torch.maximum(e[:, 1:, :], dy)
    e[:, :-1, :] = torch.maximum(e[:, :-1, :], dy)
    return e


def flying_loss(pred_al, gt, valid, r=2):
    """At GT edges (dilated r), the aligned prediction must be near the local foreground (max inverse depth) or
    background (min) value, not in between. Normalised like the SSI residual."""
    v = valid.float()
    big = torch.where(valid, gt, torch.full_like(gt, -1e9))
    small = torch.where(valid, gt, torch.full_like(gt, 1e9))
    fg = _maxpool(big, r)
    bg = -_maxpool(-small, r)
    band = _maxpool(gt_edges(gt, valid), r) * v
    d = torch.minimum((pred_al - fg).abs(), (pred_al - bg).abs())
    sc = _scale(gt, v)[..., None, None]
    return (band * d / sc).sum() / band.sum().clamp(min=1.0)


def hq_metrics(pred_inv, gt_inv, valid, tol=(1, 2), thr=0.06, trunc=10.0):
    """Full-res boundary metrics for one frame (torch, (H,W)). Prediction aligned in inverse depth first."""
    from scipy.ndimage import distance_transform_edt
    v = valid & (gt_inv > 0)
    p, t = pred_inv[v].double(), gt_inv[v].double()
    mp, mt = p.mean(), t.mean()
    s = ((p - mp) * (t - mt)).sum() / ((p - mp) ** 2).sum().clamp(min=1e-20)
    b = mt - s * mp
    al = (pred_inv.double() * s + b).float().clamp(min=float(t.min()) * 0.5)
    d, gd = 1 / al, 1 / gt_inv.clamp(min=1e-12)
    rel = ((d - gd).abs() / gd)[v]
    ratio = torch.maximum(d / gd, gd / d)[v]
    out = {"absrel": rel.mean().item(), "d1": (ratio < 1.25).float().mean().item()}
    ve = ~(_maxpool((~v).float()[None], 2)[0] > 0)  # eroded valid
    ge = (gt_edges(gt_inv[None], v[None], thr)[0] > 0) & ve
    pe = (gt_edges(al[None], v[None], thr)[0] > 0) & ve
    if ge.sum() > 0 and pe.sum() > 0:
        dg = torch.from_numpy(distance_transform_edt(~ge.cpu().numpy())).to(pe.device)
        dp = torch.from_numpy(distance_transform_edt(~pe.cpu().numpy())).to(pe.device)
        for k in tol:
            prec = (dg[pe] <= k).float().mean().item()
            rec = (dp[ge] <= k).float().mean().item()
            out[f"eF1@{k}"] = 2 * prec * rec / (prec + rec + 1e-9)
        out["dbe_acc"] = dg[pe].clamp(max=trunc).mean().item()
        out["dbe_comp"] = dp[ge].clamp(max=trunc).mean().item()
    else:
        for k in tol:
            out[f"eF1@{k}"] = float("nan")
        out["dbe_acc"] = out["dbe_comp"] = float("nan")
    # flying pixels: at GT edges (+-2 px), aligned prediction > 10 % (in inverse depth) away from both the
    # local foreground and background values
    big = torch.where(v, gt_inv, torch.full_like(gt_inv, -1e9))
    sml = torch.where(v, gt_inv, torch.full_like(gt_inv, 1e9))
    fg, bg = _maxpool(big[None], 2)[0], -_maxpool(-sml[None], 2)[0]
    band = (_maxpool(ge.float()[None], 2)[0] > 0) & v
    if band.any():
        fly = ((al - fg).abs() > 0.1 * fg.abs()) & ((al - bg).abs() > 0.1 * bg.abs()) & band
        out["flying"] = (fly.sum() / band.sum()).item()
    else:
        out["flying"] = float("nan")
    return out


HQ_KEYS = ["absrel", "d1", "eF1@1", "eF1@2", "flying", "dbe_acc", "dbe_comp"]


# ---- coarse sources -----------------------------------------------------------------------------------------

class Coarse:
    def __init__(self, kind, dev="cuda", student=None, refine=0, lora=None):
        self.kind, self.dev, self.refine = kind, dev, refine
        if kind == "moge3":
            if lora:
                from .moge_lora import load_lora_moge
                self.m = load_lora_moge(lora, dev)
            else:
                from moge.model.v3 import MoGeModel
                self.m = MoGeModel.from_pretrained("Ruicheng/moge-3-vitl").to(dev).eval()
        elif kind == "student":
            from .student import load_student
            self.m = load_student(student or os.path.join(HOME, ".cache/refrakt/train-tf2/da2s/student.pt"), dev)[0]

    @torch.inference_mode()
    def __call__(self, rgb):
        """rgb (3,H,W) 0..1 on device -> relative inverse depth (H,W), > 0."""
        H, W = rgb.shape[1:]
        if self.kind == "moge3":
            o = self.m.infer(rgb, num_tokens=3600, refine_steps=self.refine, use_fp16=True, apply_mask=False)
            d = o["depth"].float()
            ok = torch.isfinite(d) & (d > 0)
            inv = torch.where(ok, 1 / d.clamp(min=1e-6), torch.zeros_like(d))
            lo = inv[ok].min() if ok.any() else torch.tensor(1e-3, device=d.device)
            return torch.where(ok, inv, lo * 0.5)  # sky / invalid: farthest
        x = F.interpolate(rgb[None], (294, 518), mode="bilinear", antialias=True, align_corners=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = self.m(normalize(x)).float()
        y = F.interpolate(y[:, None], (H, W), mode="bilinear", align_corners=False)[0, 0]
        return y.clamp(min=float(y.max()) * 1e-4 + 1e-6)


def load_refiner(path, dev="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = Refiner(ck.get("encoder", "resnet34.a1_in1k"), pretrained=False)
    m.load_state_dict(ck["model"])
    return m.to(dev).eval(), ck


@torch.inference_mode()
def refine(model, rgb, coarse, tile=None):
    """rgb (3,H,W), coarse inverse depth (H,W) -> (refined inverse depth (H,W) in coarse's scale, boundary prob)."""
    cn = norm_coarse(coarse[None])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y, e, _ = model(rgb[None], cn)
    y, e = y.float()[0], torch.sigmoid(e.float()[0])
    # back from normalised log space to coarse's inverse-depth units
    lc = torch.log(coarse.clamp(min=1e-6))
    med = lc.median()
    mad = (lc - med).abs().median().clamp(min=1e-3)
    return torch.exp(y * mad + med), e


# ---- train ----------------------------------------------------------------------------------------------------

def train(a):
    from .multidata import discover, load_dataset
    from .train_multi import free_vram_gb
    dev = "cuda"
    os.makedirs(a.out, exist_ok=True)
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    if a.vram_cap_gb <= 0:
        a.vram_cap_gb = free_vram_gb() - 1.0
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram_cap_gb / total))
    stop = {"f": False}
    import signal
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("f", True))

    def note(m):
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

    def build():
        roots = discover(a.datasets)
        tr = []
        for r in roots:
            _, t, e = load_dataset(r)
            if not e:  # no held-out split yet (still being captured): skip
                continue
            tr += [x for x in t if os.path.exists(os.path.join(x["_root"], x["id"] + "_invdepth.npy"))]
        from .multidata import balanced_weights
        from .multidata import parse_shares
        w, sh = balanced_weights(tr, 0.5, targets=parse_shares(os.environ.get("REFRAKT_SHARES", "gmod=0.5,cp2077=0.2,tf2=0.15,palworld=0.15")), stylized=3.0)
        note(f"hq train frames {len(tr)} shares {sh}")
        ds = HQSet(tr, a.crop)
        smp = torch.utils.data.WeightedRandomSampler(w, 4000, replacement=True)
        return torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers, drop_last=True,
                                           sampler=smp, persistent_workers=False), [os.path.basename(r) for r in roots]

    model = Refiner().to(dev).train()
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": a.lr * 0.3},
                             {"params": [p for n, p in model.named_parameters() if not n.startswith("enc.")], "lr": a.lr}],
                            weight_decay=1e-4)
    st = {"step": 0, "elapsed": 0.0}
    ckp = os.path.join(a.out, "hq.pt")
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        st.update(ck["state"])
        note(f"resumed at step {st['step']}")
    coarse_net = Coarse("student", dev, student=a.student)
    t0 = time.time() - st["elapsed"]
    logf = open(os.path.join(a.out, "log.jsonl"), "a")

    def save(name="hq.pt"):
        st["elapsed"] = time.time() - t0
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": st, "encoder": "resnet34.a1_in1k",
                    "args": vars(a)}, os.path.join(a.out, name + ".tmp"))
        os.replace(os.path.join(a.out, name + ".tmp"), os.path.join(a.out, name))

    dl, names = build()
    last_save, last_scan = time.time(), time.time()
    while not stop["f"]:
        for bt in dl:
            rgb, gt, valid = bt["rgb"].to(dev), bt["gt"].to(dev), bt["valid"].to(dev)
            B = rgb.shape[0]
            # coarse source per sample: student (whole frame, upsampled + cropped) / teacher / degraded GT
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                ys = coarse_net.m(normalize(bt["small"].to(dev))).float()
            coarse = []
            for i in range(B):
                y0, x0, c, H, W = (int(v) for v in bt["box"][i])
                up = F.interpolate(ys[i][None, None], (H, W), mode="bilinear", align_corners=False)[0, 0, y0:y0 + c, x0:x0 + c]
                u = random.random()
                if u < 0.45:
                    ci = up.clamp(min=float(up.max()) * 1e-4 + 1e-6)
                elif u < 0.75 and bt["teacher"][i].abs().sum() > 0:
                    ci = bt["teacher"][i].to(dev).clamp(min=1e-6)
                else:
                    ci = bt["synth"][i].to(dev)
                coarse.append(ci)
            coarse = torch.stack(coarse)
            cn, med, mad = norm_coarse(coarse, stats=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y, eb, disp = model(rgb, cn)
            y, eb = y.float(), eb.float()
            w = valid.float()
            # supervise in inverse depth: exp(normalised log) keeps the hard steps; SSI aligns per crop
            pinv = torch.exp((y.clamp(-20, 20) * mad[:, None, None] + med[:, None, None]).clamp(-30, 30))
            l_ssi, res, _ = ssi_loss(pinv, gt, w)
            l_grad = gradient_loss(res, w)
            l_edge = edge_loss(res, w, edge_band(gt, w, r=1))
            s, b = fit_affine(pinv, gt, w)
            al = s[:, None, None] * pinv + b[:, None, None]
            l_fly = flying_loss(al, gt, valid)
            ge = gt_edges(gt, valid)
            pw = ((1 - ge).sum() / ge.sum().clamp(min=1)).clamp(max=50)
            l_bce = F.binary_cross_entropy_with_logits(eb, ge, pos_weight=pw, weight=_maxpool(w, 1).clamp(max=1))
            l_disp = (disp.abs().mean()) * 1e-3
            loss = l_ssi + 0.5 * l_grad + 0.5 * l_edge + a.w_fly * l_fly + 0.1 * l_bce + l_disp
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            sc = min(1.0, (st["step"] + 1) / 300)
            for g_, lr0 in zip(opt.param_groups, (a.lr * 0.3, a.lr)):
                g_["lr"] = lr0 * sc
            opt.step()
            st["step"] += 1
            if st["step"] % 20 == 0:
                rec = {"step": st["step"], "t": round(time.time() - t0), "loss": round(loss.item(), 4), "ssi": round(l_ssi.item(), 4),
                       "edge": round(l_edge.item(), 4), "fly": round(l_fly.item(), 4), "bce": round(l_bce.item(), 4),
                       "vram": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
                print(json.dumps(rec), flush=True)
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
            if time.time() - last_save > a.save_minutes * 60:
                save()
                last_save = time.time()
            if time.time() - last_scan > 300:
                last_scan = time.time()
                if [os.path.basename(r) for r in discover(a.datasets)] != names:
                    save()
                    dl, names = build()
                    break
            if stop["f"] or (a.minutes and time.time() - t0 > a.minutes * 60):
                stop["f"] = True
                break
    save()
    note(f"saved at step {st['step']}")


# ---- eval ------------------------------------------------------------------------------------------------------

def evaluate(a):
    from .multidata import discover, load_dataset
    dev = "cuda"
    co = Coarse(a.coarse, dev, student=a.student, refine=a.refine, lora=a.lora) if a.coarse != "none" else None
    model = load_refiner(a.ckpt, dev)[0] if a.ckpt else None
    res = {"coarse": a.coarse, "ckpt": a.ckpt, "sets": {}}
    for root in discover(a.datasets, a.names.split(",") if a.names else None):
        from .multidata import is_stylized
        name0, _, te0 = load_dataset(root)
        te0 = sorted([r for r in te0 if os.path.exists(os.path.join(root, r["id"] + "_invdepth.npy"))], key=lambda r: r["id"])
        subsets = [(name0, te0)]
        if any(is_stylized(r) for r in te0):  # key metric: stylized characters (non-human proportions)
            subsets.append((name0 + "/stylized", [r for r in te0 if is_stylized(r)]))
        for name, te in subsets:
          if a.max_frames and len(te) > a.max_frames:
            te = [te[i] for i in np.linspace(0, len(te) - 1, a.max_frames).round().astype(int)]
          per_c, per_r = [], []
          for r in te:
            stem = os.path.join(root, r["id"])
            rgb = torch.from_numpy(np.asarray(Image.open(stem + ".png").convert("RGB")).copy()).to(dev).permute(2, 0, 1).float() / 255
            inv = torch.from_numpy(np.load(stem + "_invdepth.npy", mmap_mode="r").astype(np.float32)).to(dev)
            valid = (torch.from_numpy(np.asarray(Image.open(stem + "_valid.png")) > 0).to(dev)) & (inv > 0)
            if valid.sum() < 1000:
                continue
            if rgb.shape[1:] != inv.shape:
                rgb = F.interpolate(rgb[None], inv.shape, mode="bilinear", align_corners=False)[0]
            c = co(rgb)
            per_c.append(hq_metrics(c, inv, valid))
            if model is not None:
                rf, _ = refine(model, rgb, c)
                per_r.append(hq_metrics(rf, inv, valid))
          summ = lambda per: {k: round(float(np.nanmedian([p[k] for p in per])), 4) for k in HQ_KEYS} if per else {}
          res["sets"][name] = {"n": len(per_c), "coarse": summ(per_c), "refined": summ(per_r)}
          print(name, json.dumps(res["sets"][name]), flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    return res


def infer(a):
    dev = "cuda"
    co = Coarse(a.coarse, dev, student=a.student, refine=a.refine, lora=a.lora)
    model = load_refiner(a.ckpt, dev)[0]
    os.makedirs(a.out, exist_ok=True)
    for p in a.images:
        rgb = torch.from_numpy(np.asarray(Image.open(p).convert("RGB")).copy()).to(dev).permute(2, 0, 1).float() / 255
        c = co(rgb)
        rf, e = refine(model, rgb, c)
        b = os.path.join(a.out, os.path.splitext(os.path.basename(p))[0])
        np.save(b + "_invdepth.npy", rf.cpu().numpy().astype(np.float32))
        v = rf.cpu().numpy()
        lo, hi = np.percentile(v, 0.5), np.percentile(v, 99.5)
        Image.fromarray((np.clip((v - lo) / max(hi - lo, 1e-9), 0, 1) * 65535).astype(np.uint16)).save(b + "_depth16.png")
        Image.fromarray((e.cpu().numpy() * 255).astype(np.uint8)).save(b + "_edges.png")
        print("wrote", b + "_invdepth.npy", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--datasets", default=DATASETS)
    t.add_argument("--resume")
    t.add_argument("--student", default=os.path.join(HOME, ".cache/refrakt/train-tf2/da2s/student.pt"))
    t.add_argument("--crop", type=int, default=448)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--lr-scale", type=float, default=1.0)
    t.add_argument("--w-fly", type=float, default=0.5)
    t.add_argument("--minutes", type=float, default=0)
    t.add_argument("--save-minutes", type=float, default=10)
    t.add_argument("--vram-cap-gb", type=float, default=3.5)
    for name in ("eval", "infer"):
        e = sub.add_parser(name)
        e.add_argument("--ckpt")
        e.add_argument("--coarse", default="moge3", choices=("moge3", "student", "none"))
        e.add_argument("--student")
        e.add_argument("--refine", type=int, default=1, help="MoGe-3 SSR steps")
        e.add_argument("--lora")
        if name == "eval":
            e.add_argument("--datasets", default=DATASETS)
            e.add_argument("--names")
            e.add_argument("--max-frames", type=int, default=60)
            e.add_argument("--json")
        else:
            e.add_argument("images", nargs="+")
            e.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        a.lr *= a.lr_scale
        if a.resume is None and os.path.exists(os.path.join(a.out, "hq.pt")):
            a.resume = os.path.join(a.out, "hq.pt")
        return train(a)
    if a.cmd == "eval":
        evaluate(a)
        return 0
    infer(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
