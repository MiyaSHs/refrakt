# SPDX-License-Identifier: MIT-0
"""Post looks on studio RGB (augmentation; depth and mask never change). Mild and random per frame.

Math ported from refrakt's own effect shaders (shaders/effects/*.comp, MIT-0) to numpy / OpenCV:
  grade      color_grade.comp: exposure, white balance (temp / tint, luminance kept), lift / gain, gamma,
             contrast, saturation, vibrance
  tone       split toning (LUT-ish tint): shadows towards one hue, highlights towards another
  bloom      threshold + 3-level Gaussian pyramid glow (screen-space bloom as games do it)
  ca         chromatic_aberration.comp: radial channel shift (r out, b in), growing with radius^power
  blur       mild Gaussian blur (upscaler / TAA softness) or
  sharpen    sharpen.comp: adaptive unsharp mask, clamped to the 3x3 min / max (+ halo)
  vignette   vignette.comp: smoothstep falloff from `start` over `soft`, aspect-mixed radius
  grain      film_grain.comp: two-octave value noise, mid-tone weighted, optional colour grain
  jpeg       JPEG re-encode at quality 35-85 (block / ringing artefacts of captures and streams)

`look_params(rng)` draws the parameters (record field `looks`), `apply_looks(info, rgb)` applies them (uint8 in /
uint8 out; deterministic for a given info).
"""
import math

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def look_params(rng):
    """rng: random.Random. -> dict (empty = no look)."""
    p = {}
    if rng.random() < 0.6:
        p["grade"] = {"exposure": round(rng.uniform(-0.35, 0.3), 3), "temp": round(rng.uniform(-0.6, 0.6), 3),
                      "tint": round(rng.uniform(-0.35, 0.35), 3), "contrast": round(rng.uniform(0.85, 1.2), 3),
                      "sat": round(rng.uniform(0.7, 1.3), 3), "vib": round(rng.uniform(-0.2, 0.35), 3),
                      "lift": round(rng.uniform(-0.03, 0.05), 3), "gain": round(rng.uniform(0.9, 1.08), 3),
                      "gamma": round(rng.uniform(0.9, 1.12), 3)}
    if rng.random() < 0.2:
        h = rng.random()
        p["tone"] = {"shadow_hue": round(h, 3), "high_hue": round((h + rng.uniform(0.35, 0.65)) % 1, 3),
                     "amount": round(rng.uniform(0.03, 0.1), 3), "balance": round(rng.uniform(-0.2, 0.2), 3)}
    if rng.random() < 0.3:
        p["bloom"] = {"thr": round(rng.uniform(0.6, 0.85), 3), "k": round(rng.uniform(0.15, 0.55), 3),
                      "sigma": round(rng.uniform(0.006, 0.02), 4)}
    if rng.random() < 0.2:
        p["ca"] = {"px": round(rng.uniform(0.8, 3.0), 2), "power": round(rng.uniform(1.0, 2.5), 2)}
    r = rng.random()
    if r < 0.15:
        p["blur"] = round(rng.uniform(0.4, 0.9), 3)
    elif r < 0.35:
        p["sharpen"] = {"amount": round(rng.uniform(0.15, 0.6), 3), "halo": round(rng.uniform(0.0, 0.15), 3)}
    if rng.random() < 0.35:
        p["vignette"] = {"strength": round(rng.uniform(0.15, 0.45), 3), "start": round(rng.uniform(0.45, 0.7), 3),
                         "soft": round(rng.uniform(0.3, 0.6), 3), "aspect": round(rng.uniform(0.0, 1.0), 2)}
    if rng.random() < 0.3:
        p["grain"] = {"amount": round(rng.uniform(0.1, 0.35), 3), "size": round(rng.uniform(1.0, 2.5), 2),
                      "colour": round(rng.uniform(0.0, 0.5), 2) if rng.random() < 0.4 else 0.0,
                      "mid": round(rng.uniform(0.3, 1.0), 2)}
    if rng.random() < 0.3:
        p["jpeg"] = rng.randint(35, 85)
    if p:
        p["seed"] = rng.randrange(1 << 30)
    return p


def srgb_to_lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.maximum(c, 0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def grade(x, g):
    """color_grade.comp on sRGB float x (H, W, 3)."""
    lin = srgb_to_lin(x) * 2.0 ** g["exposure"]
    k = np.array([1 + 0.25 * g["temp"], 1.0, 1 - 0.25 * g["temp"]], np.float32)
    k *= np.array([1 + 0.12 * g["tint"], 1 - 0.2 * g["tint"], 1 + 0.12 * g["tint"]], np.float32)
    lin = lin * (k / max(float(k @ LUMA), 1e-4))
    c = lin_to_srgb(lin)
    c = c * g["gain"] + g["lift"] * (1 - np.minimum(c, 1))
    c = np.power(np.maximum(c, 0), 1 / max(g["gamma"], 1e-3))
    c = np.maximum((c - 0.5) * g["contrast"] + 0.5, 0)
    l = (c @ LUMA)[..., None]
    c = np.maximum(l + (c - l) * g["sat"], 0)
    mx, mn = c.max(-1, keepdims=True), c.min(-1, keepdims=True)
    sat = np.clip((mx - mn) / np.maximum(mx, 1e-4), 0, 1)
    return l + (c - l) * (1 + g["vib"] * (1 - sat))


def split_tone(x, t):
    import colorsys
    sh = np.array(colorsys.hsv_to_rgb(t["shadow_hue"], 1, 1), np.float32)
    hi = np.array(colorsys.hsv_to_rgb(t["high_hue"], 1, 1), np.float32)
    sh, hi = sh - sh @ LUMA, hi - hi @ LUMA  # pure chroma offsets, luminance kept
    l = np.clip(x @ LUMA, 0, 1)[..., None]
    w = np.clip(l + t["balance"], 0, 1)
    return x + t["amount"] * ((1 - w) * sh + w * hi)


def bloom(x, b):
    import cv2
    h, w = x.shape[:2]
    br = np.clip(x - b["thr"], 0, None) / max(1e-3, 1 - b["thr"])
    acc = np.zeros_like(x)
    for lvl, wt in ((4, 0.5), (8, 0.3), (16, 0.2)):
        sm = cv2.resize(br, (max(1, w // lvl), max(1, h // lvl)), interpolation=cv2.INTER_AREA)
        sm = cv2.GaussianBlur(sm, (0, 0), max(0.6, b["sigma"] * w / lvl * (lvl / 4) ** 0.5))
        acc += wt * cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
    return x + b["k"] * acc * (1 - np.clip(x, 0, 1) * 0.5)  # soft add: highlights do not clip as hard


def chroma(x, c):
    import cv2
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = (xx + 0.5) / w - 0.5, (yy + 0.5) / h - 0.5
    asp = w / h
    r = np.sqrt((dx * asp) ** 2 + dy ** 2) / math.hypot(0.5 * asp, 0.5)
    amt = np.clip(r, 0, 1) ** c["power"]
    ln = np.sqrt(dx * dx + dy * dy) + 1e-6
    sx, sy = dx / ln * amt * c["px"], dy / ln * amt * c["px"]  # pixels (shader: px / size in uv)
    out = x.copy()
    for ch, sgn in ((0, 1.0), (2, -1.0)):  # red samples outward, blue inward, green stays
        out[..., ch] = cv2.remap(np.ascontiguousarray(x[..., ch]), xx + sgn * sx * 0.5, yy + sgn * sy * 0.5,
                                 cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out


def sharpen(x, s):
    import cv2
    blur = cv2.filter2D(x, -1, np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 16,
                        borderType=cv2.BORDER_REFLECT)
    k = np.ones((3, 3), np.uint8)
    mn, mx = cv2.erode(x, k), cv2.dilate(x, k)
    rng_ = mx @ LUMA - mn @ LUMA
    adapt = 1 - np.clip(rng_ / 0.25, 0, 1) ** 2 * (3 - 2 * np.clip(rng_ / 0.25, 0, 1))
    gain = (s["amount"] * (0.35 + 0.65 * adapt) * 1.5)[..., None]
    out = x + (x - blur) * gain
    widen = (mx - mn) * s["halo"]
    return np.clip(out, mn - widen, mx + widen)


def vignette(x, v):
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = (xx + 0.5) / w * 2 - 1, (yy + 0.5) / h * 2 - 1
    dx *= 1 + (w / h - 1) * min(max(v["aspect"], 0), 1)
    r = np.sqrt(dx * dx + dy * dy) * 0.70710678
    t = np.clip((r - v["start"]) / max(v["soft"], 1e-3), 0, 1)
    f = 1 - v["strength"] * t * t * (3 - 2 * t)
    return lin_to_srgb(srgb_to_lin(np.clip(x, 0, None)) * f[..., None])


def _value_noise(h, w, size, g):
    import cv2
    gh, gw = int(math.ceil(h / size)) + 2, int(math.ceil(w / size)) + 2
    n = g.random((gh, gw), dtype=np.float32)
    return cv2.resize(n, (int(gw * size), int(gh * size)), interpolation=cv2.INTER_CUBIC)[:h, :w]


def grain(x, gp, seed):
    h, w = x.shape[:2]
    g = np.random.default_rng(seed)
    s = gp["size"]
    n = _value_noise(h, w, s, g) + _value_noise(h, w, s / 1.7, g) - 1.0
    gc = np.repeat(n[..., None], 3, -1)
    if gp["colour"] > 0:
        col = np.stack([_value_noise(h, w, s, g) for _ in range(3)], -1) * 2 - 1
        gc = gc + (col - gc) * gp["colour"]
    l = np.minimum(x @ LUMA, 1)
    wmid = 1 - np.abs(l * 2 - 0.8) ** 2
    wt = 1 + (np.clip(np.maximum(wmid, 1 - l), 0, 1) - 1) * gp["mid"]
    return x + gc * gp["amount"] * 0.15 * wt[..., None]


def apply_looks(info, rgb):
    """uint8 (H, W, 3) RGB -> uint8 with the looks of `info` (look_params)."""
    import cv2
    if not info:
        return rgb
    x = rgb.astype(np.float32) / 255
    if "grade" in info:
        x = grade(x, info["grade"])
    if "tone" in info:
        x = split_tone(x, info["tone"])
    if "bloom" in info:
        x = bloom(x, info["bloom"])
    x = np.clip(x, 0, 1).astype(np.float32)
    if "ca" in info:
        x = chroma(x, info["ca"])
    if "blur" in info:
        x = cv2.GaussianBlur(x, (0, 0), info["blur"])
    if "sharpen" in info:
        x = sharpen(x, info["sharpen"])
    if "vignette" in info:
        x = vignette(x, info["vignette"])
    if "grain" in info:
        x = grain(x, info["grain"], info["seed"])
    out = (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
    if "jpeg" in info:
        ok, buf = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(info["jpeg"])])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
    return np.ascontiguousarray(out)
