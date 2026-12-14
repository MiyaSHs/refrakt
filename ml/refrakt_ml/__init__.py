# SPDX-License-Identifier: MIT-0
"""refrakt ML tools: capture ingest, teacher labelling, student training, ONNX export, evaluation.

Dataset layout (one directory per session / set, compatible with the TF2 benchmark set):
    meta.jsonl                one JSON object per sample (see ingest.py for the fields)
    <id>.png                  colour, 8-bit sRGB, same size as the depth
    <id>_invdepth.npy         float32 HxW: inverse depth (or an affine function of it with positive scale); 0 = invalid
    <id>_valid.png            uint8 HxW, 255 = real engine depth usable
    <id>_teacher.npy          (label.py) float16 HxW teacher inverse depth in the same space as _invdepth
    <id>_tweight.png          (label.py) uint8 HxW teacher weight 0..255
    <id>_tsrc.png             (label.py) uint8 HxW: 0 none, 1 MoGe-3, 2 DA3MONO, 3 sky
    hud.png                   optional, 255 = pixel never changes (HUD); zero weight in training
"""
__version__ = "0.1.0"
