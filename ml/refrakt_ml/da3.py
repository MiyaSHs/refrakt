# SPDX-License-Identifier: MIT-0
"""Depth Anything 3 as a monocular base (zero-shot reference and fine-tune start).

The DA3 code (Apache-2.0, github.com/ByteDance-Seed/Depth-Anything-3) is not vendored: it is fetched to
~/.cache/refrakt/thirdparty/da3src and put on sys.path (or set REFRAKT_DA3_SRC). Weights come from the HF hub.
Licences (HF model cards, checked 2026-12-09): DA3-SMALL, DA3-BASE, DA3MONO-LARGE, DA3METRIC-LARGE, DA3-LARGE-1.1
Apache-2.0; DA3-LARGE, DA3-GIANT, DA3NESTED-GIANT-LARGE CC-BY-NC-4.0 (not usable).

Same I/O as the students: ImageNet-normalised (B,3,H,W), H and W multiples of 14 -> relative inverse depth (B,H,W).
"""
import glob
import os
import sys

import torch

REPOS = {"da3s": "depth-anything/DA3-SMALL", "da3b": "depth-anything/DA3-BASE",
         "da3mono-l": "depth-anything/DA3MONO-LARGE", "da3-l11": "depth-anything/DA3-LARGE-1.1"}


def _src():
    s = os.environ.get("REFRAKT_DA3_SRC") or next(iter(sorted(glob.glob(os.path.expanduser(
        "~/.cache/refrakt/thirdparty/da3src/*/src")))), None)
    if not s:
        raise RuntimeError("DA3 source missing: fetch github.com/ByteDance-Seed/Depth-Anything-3 to ~/.cache/refrakt/thirdparty/da3src")
    if s not in sys.path:
        sys.path.insert(0, s)


class DA3Mono(torch.nn.Module):
    def __init__(self, name="da3s"):
        super().__init__()
        _src()
        from depth_anything_3.api import DepthAnything3
        self.net = DepthAnything3.from_pretrained(REPOS.get(name, name)).model

    def forward(self, x):
        o = self.net(x[:, None])  # one view
        d = o["depth"][:, 0].float()
        inv = 1 / d.clamp(min=1e-4)
        return inv


def export_patches():
    """ONNX (opset 17) has no aten::cartesian_prod, used by DA3's RoPE position grid: replace it with the
    equivalent meshgrid form for export."""
    def cartesian_prod(*ts):
        if len(ts) == 1:
            return ts[0]
        g = torch.meshgrid(*ts, indexing="ij")
        return torch.stack([x.reshape(-1) for x in g], -1)
    torch.cartesian_prod = cartesian_prod


def load(name, dev="cuda"):
    return DA3Mono(name).to(dev).eval()
