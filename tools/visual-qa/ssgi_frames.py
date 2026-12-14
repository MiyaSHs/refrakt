# SPDX-License-Identifier: MIT-0
"""Inputs for the refrakt_ssgi QA (docs/ssgi.md test plan): for each depth-study
frame write, into OUT/<name>/:
  color_1080.png, color_2160.png  the frame at 1920x1080 / 3840x2160 (mpv shows it 1:1)
  real.npy   real engine inverse depth in refrakt's engine format at 1920 wide:
             affine in 1/z with the 99th percentile = 1 (near) and the scene ratio 40
             (the depth effects' fallback), sky / invalid = 0
  v6.npy     the v6 model output at the model size (518 wide), normalised like
             refraktd (raw min/max); static.sh -d feeds it through the shipped
             GPU upsample + refine, so depth.2 (uncertainty) is the real one
  valid.png  valid real-depth mask at 1920x1080
CPU only (onnxruntime CPU). Run with ~/.cache/refrakt/ml-venv/bin/python.

usage: ssgi_frames.py OUT [dataset/id ...]
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "depth-flicker"))
import flicker as fl  # noqa: E402
import pipeline as pl  # noqa: E402

DEFAULT = {"tf2-badlands": "tf2/tf_linux64-cp_badlands-000229", "tf2-2fort": "tf2/tf_linux64-ctf_2fort-000001",
           "gmod": "gmod-anime/gmod-gm_atomic__r0__191223__train-005298",
           "cp2077": "cp2077/cp2077-citycenter-downtown-00-000711", "palworld": "palworld/palworld-seg01-000002"}
RATIO = 40.0


def engine_format(d, valid):
    p99 = np.percentile(d[valid], 99)
    s = np.where(valid, d / max(p99, 1e-12), 0.0)
    return np.clip((s - 1.0 / RATIO) / (1.0 - 1.0 / RATIO), 0, 1).astype(np.float32)


def main():
    out = sys.argv[1]
    specs = dict(DEFAULT)
    if len(sys.argv) > 2:
        specs = {s.split("/", 1)[1]: s for s in sys.argv[2:]}
    dm = pl.Daemon(fl.MODEL_NAMES["v6"])
    for name, spec in specs.items():
        ds, fid = spec.split("/", 1)
        c, d, v = fl.load_frame(ds, fid)
        o = os.path.join(out, name)
        os.makedirs(o, exist_ok=True)
        c1 = cv2.resize(c, (1920, 1080), interpolation=cv2.INTER_AREA)
        c4 = cv2.resize(c, (3840, 2160), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(os.path.join(o, "color_1080.png"), (np.clip(c1, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8))
        cv2.imwrite(os.path.join(o, "color_2160.png"), (np.clip(c4, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8))
        d1 = cv2.resize(d, (1920, 1080), interpolation=cv2.INTER_NEAREST)
        v1 = cv2.resize(v.astype(np.uint8), (1920, 1080), interpolation=cv2.INTER_NEAREST) > 0
        np.save(os.path.join(o, "real.npy"), engine_format(d1, v1))
        cv2.imwrite(os.path.join(o, "valid.png"), v1.astype(np.uint8) * 255)
        mw, mh = pl.model_size_for(1920, 1080)
        guide = pl.downscale(c1, mw, mh)
        dm.reset()
        np.save(os.path.join(o, "v6.npy"), dm.normalise(dm.raw(guide)))
        print(name, c.shape, "model", mw, mh, flush=True)


if __name__ == "__main__":
    main()
