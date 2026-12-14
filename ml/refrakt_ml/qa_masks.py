# SPDX-License-Identifier: MIT-0
"""Masks for the artifacts that hurt GTAO / screen-space GI in post mode (effects QA 2026-12-09), all derived
from engine depth only:

* sky: invalid engine depth connected to the top image border (sky / far plane), minus the HUD. The viewmodel,
  also invalid, touches the bottom border and is not included. Predictions there must be the farthest values.
* planar: pixels where the engine inverse depth is locally planar (inverse depth of a plane is affine in image
  coordinates, so its Laplacian is ~0) and away from depth edges.
* texture: planar pixels with a strong colour gradient, where a model that copies texture into depth produces
  bumps (and AO/GI then darkens texture detail).
"""
import numpy as np
import torch
import torch.nn.functional as F

LAP = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])


def laplacian(x):
    """(B,H,W) -> (B,H,W) 4-neighbour Laplacian, replicate-padded."""
    return F.conv2d(F.pad(x[:, None].float(), (1, 1, 1, 1), mode="replicate"), LAP.to(x.device)[None, None])[:, 0]


def sky_mask(valid, hud=None):
    """valid (H,W) bool numpy -> sky (H,W) bool: invalid regions touching the top border, minus the HUD."""
    from scipy.ndimage import label
    inv = ~valid
    if hud is not None:
        inv &= ~hud
    lab, n = label(inv)
    if n == 0:
        return np.zeros_like(valid)
    top = np.unique(lab[0][lab[0] > 0])
    return np.isin(lab, top)


def planar_mask(inv, valid, rel=0.02, erode=2):
    """(B,H,W) torch -> bool: valid (eroded), |Laplacian(inv)| < rel * inv."""
    v = valid.float()
    ve = -F.max_pool2d(-v[:, None], 2 * erode + 1, 1, erode)[:, 0] > 0.5
    lap = laplacian(torch.where(valid, inv, torch.zeros_like(inv)))
    return ve & (lap.abs() < rel * inv.abs().clamp(min=1e-9))


def colour_grad(rgb):
    """(B,3,H,W) 0..1 -> (B,H,W) Sobel gradient magnitude of luminance."""
    y = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2])[:, None]
    kx = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=rgb.device) / 8
    yp = F.pad(y, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(yp, kx[None, None])
    gy = F.conv2d(yp, kx.t()[None, None])
    return torch.sqrt(gx * gx + gy * gy)[:, 0]


def texture_mask(rgb, inv, valid, thr=0.06):
    """Planar engine depth + strong colour gradient. rgb (B,3,H,W) at the same size as inv."""
    return planar_mask(inv, valid) & (colour_grad(rgb) > thr)


HUD_MAX_SHARE = 0.2
_HUD = {}


def hud_mask(root, H, W):
    """The dataset's hud.png (255 = static HUD pixel) at (H, W) as bool numpy, or None. A mask covering more than
    HUD_MAX_SHARE of the frame is not a HUD (palworld's 2026-12-09 hud.png marked 60 % of the scene, from a
    static stretch of capture) and is ignored with a warning, so it cannot zero out real depth."""
    import os
    from PIL import Image
    # a mask built from the data by hud_build.py (static colour / persistent edges) wins over the capture's
    built = os.path.join(os.path.expanduser("~/.cache/refrakt/train-multi/hud"), os.path.basename(os.path.normpath(root)) + ".png")
    f = built if os.path.exists(built) else os.path.join(root, "hud.png")
    if not os.path.exists(f):
        return None
    if root not in _HUD:
        m = np.asarray(Image.open(f).convert("L")) > 0
        if m.mean() > HUD_MAX_SHARE:
            print(f"hud.png of {root} covers {100 * m.mean():.0f} % of the frame: ignored", flush=True)
            m = None
        _HUD[root] = m
    m = _HUD[root]
    if m is None:
        return None
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
