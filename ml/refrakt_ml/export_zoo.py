# SPDX-License-Identifier: MIT-0
"""Export third-party depth models to ONNX with refraktd's I/O contract.

    python -m refrakt_ml.export_zoo NAME OUT.onnx [--h 294 --w 518]
    NAME: moge2-vits-normal (MIT, Ruicheng/moge-2-vits-normal)
          da3-small         (Apache-2.0, depth-anything/DA3-SMALL)

Contract (same as Depth Anything V2 / the student): input `pixel_values` float32 (1,3,H,W)
ImageNet-normalised RGB, output `predicted_depth` float32 (1,H,W) relative inverse depth (larger =
nearer; refraktd normalises the range itself). Fixed shape: refraktd reads H/W from the ONNX input
and resamples frames to it. Wrappers undo the ImageNet normalisation where a model wants 0..1 input.

MoGe-2 note: the per-image focal/shift solve of `MoGeModel.infer` is a CPU least-squares solve that
cannot go into the graph; the export uses the raw point-map z (already near camera space for
MoGe-2) and zeroes pixels the mask marks invalid (sky). Good enough for a relative inverse depth.

Needs the proj-bench venv (torch + MoGe + Depth-Anything-3 sources, via ml/setup_venv.sh) and the
weights in HF_HOME (export HF_HOME=~/.cache/proj-bench/hf). Weights are never committed.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

MODELS = {
    "moge2-vits-normal": dict(repo="Ruicheng/moge-2-vits-normal", licence="MIT"),
    "da3-small": dict(repo="depth-anything/DA3-SMALL", licence="Apache-2.0"),
}


class MoGe2Wrap(nn.Module):
    def __init__(self, m, num_tokens):
        super().__init__()
        self.m, self.num_tokens = m, num_tokens
        self.register_buffer("mean", MEAN.clone())
        self.register_buffer("std", STD.clone())

    def forward(self, x):
        img = (x * self.std + self.mean).clamp(0, 1)
        out = self.m.forward(img, num_tokens=self.num_tokens)
        z = out["points"][..., 2]
        inv = 1.0 / z.clamp(min=1e-3)
        if "mask" in out:
            inv = torch.where(out["mask"] > 0.5, inv, torch.zeros_like(inv))
        return inv


class DA3Wrap(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m  # DepthAnything3.model (the raw network)

    def forward(self, x):
        out = self.m(x.unsqueeze(1), None, None, [], False, False, "saddle_balanced")
        d = out["depth"]
        d = d.reshape(d.shape[0], d.shape[-2], d.shape[-1])
        return 1.0 / d.clamp(min=1e-3)


def no_antialias():
    """ONNX has no antialiased resize: trace with plain bilinear (the encoder's input resize only)."""
    import torch.nn.functional as F
    orig = F.interpolate

    def interp(*args, **kw):
        kw["antialias"] = False
        return orig(*args, **kw)

    F.interpolate = interp
    # DA3's RoPE uses cartesian_prod (no ONNX symbolic): same result via meshgrid.
    torch.cartesian_prod = lambda a, b: torch.stack(torch.meshgrid(a, b, indexing="ij"), -1).reshape(-1, 2)
    return orig


def load(name, num_tokens):
    if name == "moge2-vits-normal":
        from moge.model.v2 import MoGeModel
        m = MoGeModel.from_pretrained(MODELS[name]["repo"]).eval().float()
        return MoGe2Wrap(m, num_tokens)
    if name == "da3-small":
        from depth_anything_3.api import DepthAnything3
        m = DepthAnything3.from_pretrained(MODELS[name]["repo"]).eval().float()
        return DA3Wrap(m.model)
    raise SystemExit(f"unknown model {name}; known: {', '.join(MODELS)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", choices=sorted(MODELS))
    ap.add_argument("out")
    ap.add_argument("--h", type=int, default=294)
    ap.add_argument("--w", type=int, default=518)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--num-tokens", type=int, default=1200, help="MoGe-2 base ViT tokens (speed/detail)")
    a = ap.parse_args(argv)
    model = load(a.name, a.num_tokens)
    no_antialias()
    x = torch.randn(1, 3, a.h, a.w) * 0.5
    with torch.no_grad():
        ref = model(x).numpy()
        torch.onnx.export(model, (x,), a.out, input_names=["pixel_values"], output_names=["predicted_depth"],
                          opset_version=a.opset, dynamo=False)
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump({"input": "pixel_values", "output": "predicted_depth", "h": a.h, "w": a.w, "normalize": "imagenet",
                   "output_kind": "relative_inverse_depth", "source": MODELS[a.name]["repo"],
                   "licence": MODELS[a.name]["licence"]}, f, indent=1)
    try:
        import onnxruntime as ort
    except ImportError:
        print("exported (onnxruntime not installed: no parity check)", a.out)
        return 0
    s = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    out = s.run(None, {"pixel_values": x.numpy()})[0]
    err = float(np.abs(out - ref).max() / (np.abs(ref).max() + 1e-9))
    print(f"parity {a.h}x{a.w}: shape {out.shape} max rel err {err:.2e}")
    if err > 2e-2:
        raise SystemExit("ONNX output differs from PyTorch")
    print("exported", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
