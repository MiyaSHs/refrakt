# SPDX-License-Identifier: MIT-0
"""Student model: Depth Anything V2 Small (Apache-2.0 weights, transformers implementation), or
MoGe-2 ViT-S normal (MIT; `moge2s`, point head only, output 1/z of the raw point map), or a Depth Anything 3
monocular model (`da3s`, `da3b`, `da3mono-l`; Apache-2.0, da3.py).

Same I/O as the default refraktd model so a trained student is a drop-in replacement:
input `pixel_values` (B,3,H,W) ImageNet-normalised RGB, H and W multiples of 14;
output `predicted_depth` (B,H,W) relative inverse depth (larger = nearer).
"""
import torch

STARTS = {"da2s": "depth-anything/Depth-Anything-V2-Small-hf",  # Apache-2.0
          "moge2s": "Ruicheng/moge-2-vits-normal"}  # MIT
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class MoGe2Student(torch.nn.Module):
    """MoGe-2 ViT-S with only the point head; ImageNet-normalised input -> relative inverse depth 1/z."""

    def __init__(self, repo, num_tokens=1200):
        super().__init__()
        from moge.model.v2 import MoGeModel
        self.m = MoGeModel.from_pretrained(repo)
        for h in ("normal_head", "mask_head", "scale_head"):
            if hasattr(self.m, h):
                delattr(self.m, h)
        self.num_tokens = num_tokens
        self.register_buffer("mean", MEAN.clone(), persistent=False)
        self.register_buffer("std", STD.clone(), persistent=False)

    def forward(self, x):
        img = (x * self.std + self.mean).clamp(0, 1)
        z = self.m.forward(img, num_tokens=self.num_tokens)["points"][..., 2]
        return 1.0 / z.float().clamp(min=1e-3)


class Student(torch.nn.Module):
    def __init__(self, start="da2s", pretrained=True, config=None):
        super().__init__()
        from transformers import AutoConfig, AutoModelForDepthEstimation
        repo = STARTS.get(start)
        self.start = start
        if start.startswith("da2s-l"):  # depth-pruned DA2-S (students.py)
            from .students import da2_pruned
            self.net = da2_pruned(int(start[6:]), pretrained, config)
            return
        if start.startswith("cnn-"):  # timm CNN encoder + DPT-lite decoder (students.py)
            from .students import CNNDepth
            self.net = CNNDepth(start[4:], pretrained)
            return
        if start.startswith("da3"):  # Depth Anything 3 (da3.py; weights from the HF cache, a checkpoint overrides them)
            from .da3 import DA3Mono
            self.net = DA3Mono(start)
            return
        if start == "moge2s":  # weights come from the HF cache; a checkpoint's state dict overrides them
            self.net = MoGe2Student(repo)
            return
        if config is not None:  # from a checkpoint: no hub access needed
            from transformers import DepthAnythingConfig
            self.net = AutoModelForDepthEstimation.from_config(DepthAnythingConfig.from_dict(config))
        elif pretrained:
            self.net = AutoModelForDepthEstimation.from_pretrained(repo, use_kernels=False)
        else:
            self.net = AutoModelForDepthEstimation.from_config(AutoConfig.from_pretrained(repo))
        self.start = start

    def forward(self, pixel_values):
        if self.start == "moge2s" or self.start.startswith(("cnn-", "da3")):
            return self.net(pixel_values)
        return self.net(pixel_values=pixel_values).predicted_depth

    def param_groups(self, lr_backbone, lr_head):
        bb, head = [], []
        for n, p in self.net.named_parameters():
            if not p.requires_grad:  # frozen (freeze_early)
                continue
            (bb if n.startswith(("backbone.", "m.encoder.", "enc.", "net.backbone.")) else head).append(p)
        return [{"params": bb, "lr": lr_backbone}, {"params": head, "lr": lr_head}]


def vit_blocks(model):
    """The ViT block list of a DA3 / DA2 student (for freezing and checkpointing), or None."""
    n = model.net
    for path in ("net.backbone.pretrained.blocks", "backbone.encoder.layer"):
        o = n
        try:
            for a in path.split("."):
                o = getattr(o, a)
            return o
        except AttributeError:
            continue
    return None


def freeze_early(model, k, bf16=False):
    """Freeze patch embedding + the first k ViT blocks (bigger bases on 16 GB; keeps the pretrained low-level
    features, which also keeps DA3's clean flat regions)."""
    blocks = vit_blocks(model)
    if blocks is None or k <= 0:
        return 0
    for n, p in model.net.named_parameters():
        if "patch_embed" in n or n.endswith(("cls_token", "pos_embed", "register_tokens", "mask_token", "camera_token")):
            p.requires_grad_(False)
    for b in list(blocks)[:k]:
        for p in b.parameters():
            p.requires_grad_(False)
        if bf16:  # frozen weights only ever run under autocast: keep them in bf16 (half the VRAM)
            b.to(torch.bfloat16)
            b.register_forward_pre_hook(lambda m, args, kw: (tuple(a.to(torch.bfloat16) if torch.is_tensor(a) and a.is_floating_point() else a for a in args), kw), with_kwargs=True)
            # ...and hand fp32 back at the boundary: fp32 code (trainable blocks, norms, head) outside autocast, e.g.
            # the fp32 HQ eval / art check, otherwise gets bf16 activations (layer_norm dtype error, 2026-12-11)
            b.register_forward_hook(lambda m, args, out: _to_f32(out))
    return k


def _to_f32(x):
    if torch.is_tensor(x):
        return x.float() if x.dtype == torch.bfloat16 else x
    if isinstance(x, (tuple, list)):
        return type(x)(_to_f32(v) for v in x)
    return x


def grad_checkpoint(model):
    """Activation checkpointing on every trainable ViT block (ViT-L at 518x294 on 16 GB)."""
    import functools
    from torch.utils.checkpoint import checkpoint
    blocks = vit_blocks(model)
    if blocks is None:
        return 0
    n = 0
    for b in blocks:
        if not any(p.requires_grad for p in b.parameters()):
            continue
        f = b.forward

        @functools.wraps(f)
        def g(*args, _f=f, **kw):
            if torch.is_grad_enabled():
                return checkpoint(_f, *args, use_reentrant=False, **kw)
            return _f(*args, **kw)
        b.forward = g
        n += 1
    return n


def load_student(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = Student(ck.get("start", "da2s"), pretrained=False, config=ck.get("config"))
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck
