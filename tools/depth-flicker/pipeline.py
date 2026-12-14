# SPDX-License-Identifier: MIT-0
"""CPU model of refrakt's post-mode depth pipeline, for offline measurements.

Mirrors, step by step:
  providers/depth/shaders/depth_downscale.comp  (box downscale to the model size, RGBA8)
  daemon engine (GPU path): bilinear resample to a fixed-size model, ONNX run,
      raw min/max -> RangeTracker (alpha 0.25) -> normalise 0..1, resample back
  providers/depth/shaders/depth_upsample.comp   (joint-bilateral upsample, 4x4 low-res taps)
  providers/depth/shaders/depth_temporal.comp   (`[depth] smooth`, full-res EMA)
Not bit-exact (fp32 vs fp16, cv2 vs shader footprints); good enough to compare
filters against each other on the same inputs.
"""
import json
import os

import cv2
import numpy as np

MODELS = os.path.expanduser("~/.local/share/refrakt/models")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def round14(v):
    return max(14, (v + 7) // 14 * 14)


def model_size_for(w, h, width=518):
    mw = round14(width)
    return mw, round14(int(mw * h / max(1, w) + 0.5))


class Daemon:
    """refraktd: ONNX model + RangeTracker normalisation (GPU path: raw min/max)."""

    def __init__(self, name):
        import onnxruntime as ort

        path = name if name.endswith(".onnx") else os.path.join(MODELS, name + ".onnx")  # registry name or file
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(os.environ.get("FLICKER_THREADS", "6"))
        self.s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0]
        self.out = self.s.get_outputs()[0].name
        meta = path[:-5] + ".json"
        shape = self.inp.shape
        self.fixed = isinstance(shape[2], int) and isinstance(shape[3], int)
        self.h, self.w = (shape[2], shape[3]) if self.fixed else (None, None)
        if os.path.exists(meta):
            j = json.load(open(meta))
            self.h, self.w = j.get("h", self.h), j.get("w", self.w)
        self.reset()

    def reset(self):
        self.lo, self.hi, self.valid = 0.0, 1.0, False

    def raw(self, rgba8_low):
        """Unnormalised model output at the low (exchange) resolution."""
        lh, lw = rgba8_low.shape[:2]
        x = rgba8_low[..., :3].astype(np.float32) / 255.0
        if self.fixed and (lw, lh) != (self.w, self.h):
            x = cv2.resize(x, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        y = self.s.run([self.out], {self.inp.name: x})[0].reshape(x.shape[2:])
        if y.shape != (lh, lw):
            y = cv2.resize(y, (lw, lh), interpolation=cv2.INTER_LINEAR)
        return y.astype(np.float32)

    def normalise(self, y, alpha=0.25):
        lo, hi = float(np.nanmin(y)), float(np.nanmax(y))
        if not self.valid:
            self.lo, self.hi, self.valid = lo, hi, True
        else:
            self.lo += alpha * (lo - self.lo)
            self.hi += alpha * (hi - self.hi)
        if self.hi - self.lo < 1e-6:
            self.hi = self.lo + 1e-6
        return np.clip((y - self.lo) / (self.hi - self.lo), 0, 1).astype(np.float32)


def downscale(color01, mw, mh):
    """depth_downscale.comp: box filter -> RGBA8 (returned as uint8 HxWx3)."""
    c = cv2.resize(color01, (mw, mh), interpolation=cv2.INTER_AREA)
    return (np.clip(c, 0, 1) * 255 + 0.5).astype(np.uint8)


def jb_upsample(color01, depth_low, guide_low8, sigma_s=1.0, sigma_r=0.08):
    """depth_upsample.comp (current shader): 4x4 low-res taps, spatial x colour weights."""
    H, W = color01.shape[:2]
    lh, lw = depth_low.shape
    g = guide_low8.astype(np.float32) / 255.0
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    lx = (xs + 0.5) * lw / W - 0.5
    ly = (ys + 0.5) * lh / H - 0.5
    bx, by = np.floor(lx).astype(np.int32), np.floor(ly).astype(np.int32)
    is2, ir2 = 0.5 / sigma_s**2, 0.5 / sigma_r**2
    sw = np.zeros((H, W), np.float32)
    sd = np.zeros((H, W), np.float32)
    for j in range(-1, 3):
        for i in range(-1, 3):
            qx, qy = bx + i, by + j
            dx, dy = qx - lx, qy - ly
            cx, cy = np.clip(qx, 0, lw - 1), np.clip(qy, 0, lh - 1)
            dc = g[cy, cx] - color01
            w = np.exp(-(dx * dx + dy * dy) * is2 - (dc * dc).sum(-1) * ir2)
            sw += w
            sd += w * depth_low[cy, cx]
    bil = cv2.resize(depth_low, (W, H), interpolation=cv2.INTER_LINEAR)
    return np.where(sw > 1e-5, sd / np.maximum(sw, 1e-12), bil).astype(np.float32)


def warp(img, mv, border=np.nan):
    """Sample img (previous frame) at x + mv (mv = px offset to the previous frame)."""
    H, W = img.shape[:2]
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    mx, my = xs + mv[..., 0], ys + mv[..., 1]
    out = cv2.remap(img.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0)
    inside = (mx >= -0.5) & (mx <= W - 0.5) & (my >= -0.5) & (my <= H - 0.5)
    if out.ndim == 3:
        out[~inside] = border
    else:
        out = np.where(inside, out, border)
    return out, inside


class LegacySmooth:
    """depth_temporal.comp (`[depth] smooth = w`, smooth_reject = r): full-res EMA."""

    def __init__(self, hist_weight=0.6, reject=0.1):
        self.w, self.r, self.hist = hist_weight, reject, None

    def __call__(self, cur, mv=None, conf=None, cut=False, **_):
        if self.hist is None or cut:
            self.hist = cur.copy()
            return cur
        if mv is not None:
            hist, inside = warp(self.hist, mv, border=0)
        else:
            hist, inside = self.hist, np.ones_like(cur, bool)
        w = self.w * (np.clip(conf, 0, 1) if conf is not None else 1.0)
        w = np.where(inside, w, 0.0)
        w = w * np.clip(2 - 2 * np.abs(cur - hist) / max(self.r, 1e-4), 0, 1)
        self.hist = (cur + (hist - cur) * w).astype(np.float32)
        return self.hist
