# SPDX-License-Identifier: MIT-0
"""Faster student architectures (same I/O as Student: ImageNet-normalised RGB -> relative inverse depth).

* `da2s-l{N}`: Depth Anything V2 Small with only N of its 12 ViT blocks (depth pruning), initialised from the
  pretrained weights (Apache-2.0); the DPT head keeps its 4 taps at the kept blocks closest to 3/6/9/12.
* `cnn-<timm name>`: an ImageNet-pretrained timm CNN encoder (Apache-2.0 / MIT weights only) + a light
  DPT-style decoder (FPN fusion with residual conv units, 1/2-res head). Input of any size: padded to a
  multiple of 32 inside the graph, output cropped back.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

DA2S_REPO = "depth-anything/Depth-Anything-V2-Small-hf"

# blocks kept per depth (0-based indices into the 12 blocks); the 4 DPT taps sit on the last 4 listed in TAPS
KEEP = {12: list(range(12)), 9: [0, 1, 2, 4, 5, 7, 8, 10, 11], 8: [0, 2, 3, 5, 6, 8, 9, 11],
        6: [0, 2, 5, 7, 8, 11], 4: [2, 5, 8, 11]}
ORIG_TAPS = (2, 5, 8, 11)

# timm encoders with permissive weights (licence of the pretrained tag)
CNN_ENCODERS = {
    "mnv4m": ("mobilenetv4_conv_medium.e500_r256_in1k", "Apache-2.0"),
    "mnv4s": ("mobilenetv4_conv_small.e2400_r224_in1k", "Apache-2.0"),
    "mnv4hm": ("mobilenetv4_hybrid_medium.e500_r224_in1k", "Apache-2.0"),
    "effvitb1": ("efficientvit_b1.r224_in1k", "Apache-2.0"),
    "repvitm1": ("repvit_m1_1.dist_450e_in1k", "Apache-2.0"),
    "resnet18": ("resnet18.a1_in1k", "Apache-2.0"),
}


def da2_pruned(n_layers, pretrained=True, config=None):
    """-> transformers DepthAnythingForDepthEstimation with n_layers ViT blocks."""
    from transformers import AutoModelForDepthEstimation, DepthAnythingConfig
    if config is not None:
        return AutoModelForDepthEstimation.from_config(DepthAnythingConfig.from_dict(config))
    keep = KEEP[n_layers]
    taps = [keep.index(t) + 1 for t in ORIG_TAPS]  # stage names are 1-based
    full = AutoModelForDepthEstimation.from_pretrained(DA2S_REPO, use_kernels=False) if pretrained else None
    cfg = DepthAnythingConfig.from_pretrained(DA2S_REPO)
    bc = cfg.backbone_config
    bc.num_hidden_layers = n_layers
    bc.stage_names = ["stem"] + [f"stage{i}" for i in range(1, n_layers + 1)]
    bc.out_features = [f"stage{t}" for t in taps]
    bc.out_indices = taps
    m = AutoModelForDepthEstimation.from_config(cfg)
    if full is not None:
        sd = full.state_dict()
        new = {}
        for k, v in sd.items():
            if ".encoder.layer." in k:
                pre, rest = k.split(".encoder.layer.")
                i, tail = rest.split(".", 1)
                if int(i) not in keep:
                    continue
                k = f"{pre}.encoder.layer.{keep.index(int(i))}.{tail}"
            new[k] = v
        missing, unexpected = m.load_state_dict(new, strict=False)
        assert not missing and not unexpected, (missing, unexpected)
    return m


class ResConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(F.relu(x))))


class Fuse(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.r1, self.r2 = ResConv(c), ResConv(c)
        self.out = nn.Conv2d(c, c, 1)

    def forward(self, x, skip=None):
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = x + self.r1(skip)
        return self.out(self.r2(x))


class CNNDepth(nn.Module):
    """timm encoder (features at strides 4..32) + DPT-lite decoder -> (B,H,W) relative inverse depth."""

    def __init__(self, key, pretrained=True, width=64):
        super().__init__()
        import timm
        name = CNN_ENCODERS[key][0]
        n_feat = len(timm.create_model(name, pretrained=False, features_only=True).feature_info)
        self.enc = timm.create_model(name, pretrained=pretrained, features_only=True,
                                     out_indices=tuple(range(n_feat - 4, n_feat)))  # strides 4..32
        chs = self.enc.feature_info.channels()
        self.lat = nn.ModuleList([nn.Conv2d(c, width, 1) for c in chs])
        self.fuse = nn.ModuleList([Fuse(width) for _ in chs])
        self.head = nn.Sequential(nn.Conv2d(width, width // 2, 3, padding=1), nn.ReLU(True),
                                  nn.Conv2d(width // 2, 32, 3, padding=1), nn.ReLU(True), nn.Conv2d(32, 1, 1), nn.ReLU())

    def forward(self, x):
        H, W = x.shape[-2:]
        ph, pw = (-H) % 32, (-W) % 32
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        f = self.enc(x)
        y = self.fuse[3](self.lat[3](f[3]))
        for i in (2, 1, 0):
            y = self.fuse[i](y, self.lat[i](f[i]))
        y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)  # stride 4 -> 2
        y = self.head[:4](y)
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        y = self.head[4:](y)
        return y[:, 0, :H, :W]


def prune_state_dict(sd, n_layers):
    """Full 12-block DA2-S student state dict (Student.state_dict keys) -> the da2s-l{n} layout."""
    keep = KEEP[n_layers]
    out = {}
    for k, v in sd.items():
        if ".encoder.layer." in k:
            pre, rest = k.split(".encoder.layer.")
            i, tail = rest.split(".", 1)
            if int(i) not in keep:
                continue
            k = f"{pre}.encoder.layer.{keep.index(int(i))}.{tail}"
        out[k] = v
    return out
