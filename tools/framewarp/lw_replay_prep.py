#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Turn a refrakt layer debug dump (REFRAKT_DUMP with the pre-UI grab: preui_pre.png,
preui_final.png, preui_alpha.npy, depth.npy) into a replay folder for
refrakt-lw-helper.exe --replay (Reflex 2 Frame Warp on the Vulkan route, offline).

  lw_replay_prep.py DUMP_DIR OUT_DIR [--fovy 59.8] [--near 7]

depth.npy R is refrakt's engine inverse depth (1 near .. 0 far, affine). It is passed as
reversed-Z device depth of a perspective with the given near plane and a far plane at
1e6 (n/z), which is what that inverse depth is up to scale. For mouse-look (pure
rotation) the warp does not depend on depth at all; depth only matters for
disocclusion when the camera moves.
fovy: vertical field of view. Source (GMod/TF2) fov 75 is horizontal at 4:3, so 59.8 deg
vertical at any aspect.
"""
import argparse
import pathlib
import sys

import numpy as np
from PIL import Image


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("out")
    ap.add_argument("--fovy", type=float, default=59.8)
    ap.add_argument("--near", type=float, default=7.0)
    a = ap.parse_args()
    d = pathlib.Path(a.dump)
    o = pathlib.Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    pre = np.asarray(Image.open(d / "preui_pre.png").convert("RGBA"))
    h, w = pre.shape[:2]
    pre.tofile(o / "hudless.rgba")
    depth = np.load(d / "depth.npy").astype(np.float32)[..., 0]
    if depth.shape != (h, w):
        print(f"depth {depth.shape} != frame {(h, w)}", file=sys.stderr)
        return 2
    np.clip(depth, 0.0, 1.0).astype(np.float32).tofile(o / "depth.f32")
    if (d / "preui_final.png").exists() and (d / "preui_alpha.npy").exists():
        fin = np.asarray(Image.open(d / "preui_final.png").convert("RGBA")).copy()
        fin.tofile(o / "final.rgba")
        al = np.load(d / "preui_alpha.npy").astype(np.float32)
        al = al.max(axis=-1) if al.ndim == 3 else al
        ui = fin.copy()
        ui[..., 3] = (np.clip(al, 0, 1) * 255 + 0.5).astype(np.uint8)
        ui.tofile(o / "ui.rgba")
    (o / "meta.txt").write_text(f"{w} {h} {a.fovy} {a.near} 1000000 1\n")
    print(f"{o}: {w}x{h}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
