# SPDX-License-Identifier: MIT-0
"""Export a trained student to ONNX for refraktd.

    python -m refrakt_ml.export_onnx RUN_DIR/student.pt OUT.onnx [--h 294 --w 518]

I/O matches the default model refraktd already loads: input `pixel_values` float32 (B,3,H,W)
ImageNet-normalised RGB (H, W multiples of 14), output `predicted_depth` float32 (B,H,W) relative inverse
depth. Static shape (1,3,H,W): the transformers DPT head bakes the resolution into the graph, so
export at the resolution refraktd runs (it can read it from the ONNX input shape or the .json sidecar). The export is checked against PyTorch with
onnxruntime (CPU) when it is installed. Install for refraktd: copy to ~/.local/share/refrakt/models/.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from .student import load_student


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--h", type=int, default=294)
    ap.add_argument("--w", type=int, default=518)
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args(argv)
    model, ck = load_student(a.ckpt, "cpu")
    if str(ck.get("start", "")).startswith("da3"):  # ONNX has no aten::cartesian_prod (DA3 RoPE grid)
        from .da3 import export_patches
        export_patches()
    if ck.get("start") == "moge2s":  # MoGe's encoder resize is antialiased: not expressible in ONNX
        from .export_zoo import no_antialias
        no_antialias()
    x = torch.randn(1, 3, a.h, a.w)
    torch.onnx.export(model, (x,), a.out, input_names=["pixel_values"], output_names=["predicted_depth"],
                      opset_version=a.opset, dynamo=False)
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump({"input": "pixel_values", "output": "predicted_depth", "h": a.h, "w": a.w, "normalize": "imagenet",
                   "output_kind": "relative_inverse_depth", "start": ck.get("start"), "step": ck.get("step")}, f, indent=1)
    try:
        import onnxruntime as ort
    except ImportError:
        print("exported (onnxruntime not installed: no parity check)", a.out)
        return 0
    s = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    for (h, w) in [(a.h, a.w)]:
        xi = torch.randn(1, 3, h, w)
        with torch.no_grad():
            ref = model(xi).numpy()
        out = s.run(None, {"pixel_values": xi.numpy()})[0]
        err = float(np.abs(out - ref).max() / (np.abs(ref).max() + 1e-9))
        print(f"parity {h}x{w}: shape {out.shape} max rel err {err:.2e}")
        if err > 1e-2:
            raise SystemExit("ONNX output differs from PyTorch")
    print("exported", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
