# SPDX-License-Identifier: MIT-0
"""LoRA fine-tune of the MoGe-3 ViT-L teacher (MIT) on real engine depth.

    python -m refrakt_ml.moge_lora --data DIR [--data DIR2] --holdout MAP [--holdout MAP2] --out RUN_DIR --minutes 70

What is trained: rank-r LoRA adapters on every DINOv2 block linear (qkv, proj, fc1, fc2) plus the full neck
and points head (small conv stacks). Everything else (patch embed, mask/normal/scale heads, sparse refiner)
stays frozen, so the mask the shift recovery uses is unchanged. Only real engine depth supervises (no
teacher labels, the teacher is what is being trained); HUD pixels and invalid depth get zero weight.

Loss on the SSR-0 point map z (output of the exp remap, before the shift that infer() recovers):
  SSI L1 on inverse depth 1/z (affine fit, as the benchmark scores) + multi-scale gradient matching on the
  normalised residual + scale-invariant L1 on log z (keeps the depth itself consistent, so infer()'s
  focal/shift recovery still sees a sane point map).
Memory: bf16 autocast + gradient checkpointing on the ViT blocks; batch 2 random crops of the 960x540 cache,
token count drawn from --tokens (default 1200..2400), ~7 GB peak.

Output: RUN_DIR/lora.pt (adapters + neck + points head state, small) and RUN_DIR/log.jsonl. Load with
load_lora_moge(path) or `evaluate --zoo moge3 --lora RUN_DIR/lora.pt` / `label --lora ...`.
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
import torch.nn.functional as F
from PIL import Image

from .data import jitter, load_meta, split_groups
from .losses import gradient_loss, ssi_loss

REPO = "Ruicheng/moge-3-vitl"
TARGETS = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")
FULL = ("neck.", "points_head.")


class LoRALinear(torch.nn.Module):
    """y = W x + (alpha / r) * B(A(x)); W frozen, B zero-initialised (starts as the base model)."""

    def __init__(self, base, r=16, alpha=16.0):
        super().__init__()
        self.base = base
        self.r, self.scale = r, alpha / r
        self.A = torch.nn.Parameter(torch.empty(r, base.in_features))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    @property
    def weight(self):  # some code inspects .weight (dtype/device)
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale

    def merged_weight(self):
        return self.base.weight + (self.B @ self.A).to(self.base.weight.dtype) * self.scale


def apply_lora(model, r=16, alpha=16.0, targets=TARGETS):
    """Wrap the encoder's block linears in place. Returns the number of wrapped layers."""
    n = 0
    for name, mod in list(model.encoder.named_modules()):
        for t in targets:
            parent_name, _, child = t.rpartition(".")
            if name.endswith(parent_name) and isinstance(getattr(mod, child, None), torch.nn.Linear) and ".blocks." in f".{name}.":
                setattr(mod, child, LoRALinear(getattr(mod, child), r, alpha))
                n += 1
    return n


def trainable_state(model):
    """Only what the fine-tune changes: LoRA A/B and the fully trained modules."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items()
            if k.endswith((".A", ".B")) or k.startswith(FULL)}


def merge_lora(model):
    """Fold the adapters into plain nn.Linear weights (inference speed = base model)."""
    for name, mod in list(model.named_modules()):
        for cn, c in list(mod.named_children()):
            if isinstance(c, LoRALinear):
                lin = c.base
                with torch.no_grad():
                    lin.weight.copy_(c.merged_weight())
                setattr(mod, cn, lin)
    return model


def load_lora_moge(path, device="cuda", merge=True):
    """MoGe-3 ViT-L with a fine-tune from moge_lora.py applied (merged by default)."""
    from moge.model.v3 import MoGeModel
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = MoGeModel.from_pretrained(ck.get("repo", REPO))
    apply_lora(m, ck["r"], ck["alpha"], tuple(ck.get("targets", TARGETS)))
    missing, unexpected = m.load_state_dict(ck["state"], strict=False)
    if unexpected:
        raise RuntimeError(f"{path}: unexpected keys {unexpected[:4]}")
    if merge:
        merge_lora(m)
    return m.to(device).eval()


class RealDepthSet(torch.utils.data.Dataset):
    """960x540 cache of colour + true inverse depth + valid (HUD removed); random crops at a random scale."""

    def __init__(self, recs, res_h=540, epoch_len=1000):
        self.recs, self.res_h, self.epoch_len = recs, res_h, epoch_len
        self.cache = {}

    def __len__(self):
        return self.epoch_len

    def get(self, r):
        k = (r["_root"], r["id"])
        if k not in self.cache:
            stem = os.path.join(r["_root"], r["id"])
            im = Image.open(stem + ".png").convert("RGB")
            W, H = im.size
            st = max(1, H // self.res_h)
            w, h = W // st, H // st
            rgb = torch.from_numpy(np.asarray(im.resize((w, h), Image.BOX)).copy()).permute(2, 0, 1)
            inv = torch.from_numpy(np.load(stem + "_invdepth.npy").astype(np.float32))[::st, ::st][:h, :w]
            v = torch.from_numpy(np.asarray(Image.open(stem + "_valid.png")) > 0)[::st, ::st][:h, :w] & (inv > 0)
            hud = os.path.join(r["_root"], "hud.png")
            if os.path.exists(hud):
                v &= ~torch.from_numpy(np.asarray(Image.open(hud).convert("L").resize((w, h), Image.NEAREST)) > 0)
            # erode valid by 1 px: depth/colour edges disagree by a pixel after the BOX downscale
            v = ~(F.max_pool2d((~v)[None, None].float(), 3, 1, 1)[0, 0] > 0)
            self.cache[k] = (rgb, torch.where(v, inv, torch.zeros_like(inv)).half(), v)
        return self.cache[k]

    def crop(self, i, ch, cw, g):
        r = self.recs[i % len(self.recs)]
        rgb, inv, v = self.get(r)
        H, W = rgb.shape[1:]
        y0 = int(torch.randint(0, H - ch + 1, (1,), generator=g))
        x0 = int(torch.randint(0, W - cw + 1, (1,), generator=g))
        x = rgb[:, y0:y0 + ch, x0:x0 + cw].float() / 255
        t = inv[y0:y0 + ch, x0:x0 + cw].float()
        m = v[y0:y0 + ch, x0:x0 + cw].float()
        x = jitter(x, g)
        if torch.rand(1, generator=g).item() < 0.5:
            x, t, m = x.flip(-1), t.flip(-1), m.flip(-1)
        return x, t, m


def si_log_loss(z, inv_gt, w):
    """Scale-invariant L1 on log depth: |log z - log d - weighted median shift|, weighted mean."""
    losses = []
    for i in range(z.shape[0]):
        m = w[i] > 0
        if m.sum() < 64:
            continue
        r = torch.log(z[i][m].clamp(min=1e-4)) + torch.log(inv_gt[i][m])
        losses.append((r - r.detach().median()).abs().mean())
    return torch.stack(losses).mean() if losses else z.sum() * 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--holdout", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--lr-lora", type=float, default=2e-4)
    ap.add_argument("--lr-full", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--tokens", default="1200,2400", help="min,max ViT tokens per step")
    ap.add_argument("--w-grad", type=float, default=0.5)
    ap.add_argument("--w-log", type=float, default=0.5)
    ap.add_argument("--minutes", type=float, default=70)
    ap.add_argument("--steps", type=int, default=10 ** 9)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--snapshot-minutes", type=float, default=0, help="also keep lora_<min>m.pt copies every N minutes")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    from moge.model.v3 import MoGeModel

    recs = [r for d in a.data for r in load_meta(d)]
    tr, ev = split_groups(recs, a.holdout)
    tr = [r for r in tr if os.path.exists(os.path.join(r["_root"], r["id"] + "_invdepth.npy"))]
    print(f"train {len(tr)} frames with real depth, held out {len(ev)}", flush=True)
    ds = RealDepthSet(tr)
    dev = a.device
    m = MoGeModel.from_pretrained(REPO)
    for p in m.parameters():
        p.requires_grad_(False)
    n = apply_lora(m, a.rank, a.alpha)
    for k, p in m.named_parameters():
        if k.endswith((".A", ".B")) or k.startswith(FULL):
            p.requires_grad_(True)
    m.encoder.enable_gradient_checkpointing()
    m.neck.enable_gradient_checkpointing()
    m.points_head.enable_gradient_checkpointing()
    m = m.to(dev).train()
    lora_p = [p for k, p in m.named_parameters() if p.requires_grad and k.endswith((".A", ".B"))]
    full_p = [p for k, p in m.named_parameters() if p.requires_grad and k.startswith(FULL)]
    print(f"{n} LoRA layers, {sum(p.numel() for p in lora_p) / 1e6:.2f} M LoRA + {sum(p.numel() for p in full_p) / 1e6:.2f} M full params", flush=True)
    opt = torch.optim.AdamW([{"params": lora_p, "lr": a.lr_lora}, {"params": full_p, "lr": a.lr_full}], weight_decay=1e-4)
    tmin, tmax = (int(v) for v in a.tokens.split(","))
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")

    def save(name="lora.pt"):
        p = os.path.join(a.out, name)
        torch.save({"repo": REPO, "r": a.rank, "alpha": a.alpha, "targets": list(TARGETS), "state": trainable_state(m),
                    "step": step, "elapsed": time.time() - t0, "args": vars(a)}, p + ".tmp")
        os.replace(p + ".tmp", p)

    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    step, next_snap = 0, a.snapshot_minutes
    order = []
    while True:
        # one crop size + token count per batch (aspect 1.2..2.2, 55..100 % of the 960x540 cache)
        sc = 0.55 + 0.45 * torch.rand(1, generator=g).item()
        asp = 1.2 + 1.0 * torch.rand(1, generator=g).item()
        ch = min(540, round(540 * sc))
        cw = min(960, round(ch * asp))
        tok = int(tmin + (tmax - tmin) * torch.rand(1, generator=g).item())
        xs, ts, ws = [], [], []
        for _ in range(a.batch):
            if not order:
                order = torch.randperm(len(tr), generator=g).tolist()
            x, t, w = ds.crop(order.pop(), ch, cw, g)
            xs.append(x), ts.append(t), ws.append(w)
        x, tgt, w = torch.stack(xs).to(dev), torch.stack(ts).to(dev), torch.stack(ws).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            out = m.forward(x, num_tokens=tok, refine_steps=0)
        z = out["points"][..., 2].float()
        pinv = 1.0 / z.clamp(min=1e-3)
        l_ssi, res, _ = ssi_loss(pinv, tgt, w)
        l_grad = gradient_loss(res, w)
        l_log = si_log_loss(z, tgt, w)
        loss = l_ssi + a.w_grad * l_grad + a.w_log * l_log
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_p + full_p, 1.0)
        frac = min(1.0, (time.time() - t0) / (a.minutes * 60)) if a.minutes else min(1.0, step / a.steps)
        lr_sc = min(1.0, (step + 1) / a.warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        for gr, lr0 in zip(opt.param_groups, (a.lr_lora, a.lr_full)):
            gr["lr"] = lr0 * lr_sc
        opt.step()
        step += 1
        if step % 10 == 0 or step == 1:
            rec = {"step": step, "t": round(time.time() - t0, 1), "loss": round(loss.item(), 5), "ssi": round(l_ssi.item(), 5),
                   "grad": round(float(torch.as_tensor(l_grad).detach()), 5), "log": round(float(torch.as_tensor(l_log).detach()), 5), "tok": tok, "crop": [ch, cw],
                   "vram_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2) if dev.startswith("cuda") else 0}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % a.save_every == 0:
            save()
        if a.snapshot_minutes and time.time() - t0 > next_snap * 60:
            save(f"lora_{int(next_snap)}m.pt")
            next_snap += a.snapshot_minutes
        if step >= a.steps or (a.minutes and time.time() - t0 > a.minutes * 60):
            break
    save()
    print(f"saved {os.path.join(a.out, 'lora.pt')} at step {step} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
