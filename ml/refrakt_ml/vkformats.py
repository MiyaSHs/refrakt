# SPDX-License-Identifier: MIT-0
"""Decoding of raw Vulkan image dumps (parallax-cap style sessions) to numpy."""
import numpy as np

# VkFormat values (vulkan_core.h)
R8G8B8A8_UNORM, R8G8B8A8_SRGB, B8G8R8A8_UNORM, B8G8R8A8_SRGB = 37, 43, 44, 50
A8B8G8R8_UNORM, A8B8G8R8_SRGB = 51, 57
A2R10G10B10_UNORM, A2B10G10R10_UNORM = 58, 64
R16G16B16A16_UNORM, R16G16B16A16_SFLOAT, R32G32B32A32_SFLOAT = 91, 97, 109
B10G11R11_UFLOAT, E5B9G9R9_UFLOAT = 122, 123
D16_UNORM, X8_D24_UNORM, D32_SFLOAT = 124, 125, 126
D16_UNORM_S8, D24_UNORM_S8, D32_SFLOAT_S8 = 128, 129, 130

EIGHT_BIT = {R8G8B8A8_UNORM, R8G8B8A8_SRGB, B8G8R8A8_UNORM, B8G8R8A8_SRGB, A8B8G8R8_UNORM, A8B8G8R8_SRGB}
CS_SRGB, CS_SCRGB_LINEAR, CS_HDR10_PQ = 0, 1000104002, 1000104008


def _raw(path, dtype, count):
    a = np.fromfile(path, dtype=dtype)
    if a.size != count:
        raise ValueError(f"{path}: {a.size} elements, expected {count}")
    return a


def decode_depth(path, w, h, fmt):
    """Raw z-buffer -> float32 HxW in [0, 1]."""
    n = w * h
    if fmt in (D16_UNORM, D16_UNORM_S8):
        return (_raw(path, "<u2", n).reshape(h, w) / 65535.0).astype(np.float32)
    if fmt in (X8_D24_UNORM, D24_UNORM_S8):
        return ((_raw(path, "<u4", n).reshape(h, w) & 0xFFFFFF) / float(0xFFFFFF)).astype(np.float32)
    if fmt in (D32_SFLOAT, D32_SFLOAT_S8):
        return _raw(path, "<f4", n).reshape(h, w).astype(np.float32)
    raise ValueError(f"unsupported depth format {fmt}")


def _uf(v, mbits):
    e = ((v >> mbits) & 0x1F).astype(np.float32)
    m = (v & ((1 << mbits) - 1)).astype(np.float32) / (1 << mbits)
    return np.where(e == 0, m * 2.0 ** -14, (1.0 + m) * 2.0 ** (e - 15.0))


def decode_color(path, w, h, fmt):
    """-> (rgb float32 HxWx3, kind) with kind 'srgb' (display-encoded 0..1), 'unorm10' or 'linear' (HDR)."""
    n = w * h
    if fmt in (B8G8R8A8_UNORM, B8G8R8A8_SRGB):
        return _raw(path, np.uint8, n * 4).reshape(h, w, 4)[..., [2, 1, 0]].astype(np.float32) / 255.0, "srgb"
    if fmt in (R8G8B8A8_UNORM, R8G8B8A8_SRGB, A8B8G8R8_UNORM, A8B8G8R8_SRGB):
        return _raw(path, np.uint8, n * 4).reshape(h, w, 4)[..., :3].astype(np.float32) / 255.0, "srgb"
    if fmt in (A2B10G10R10_UNORM, A2R10G10B10_UNORM):
        v = _raw(path, "<u4", n).reshape(h, w)
        c = [v & 1023, (v >> 10) & 1023, (v >> 20) & 1023]
        if fmt == A2R10G10B10_UNORM:
            c = c[::-1]
        return np.stack(c, -1).astype(np.float32) / 1023.0, "unorm10"
    if fmt == R16G16B16A16_SFLOAT:
        return _raw(path, "<f2", n * 4).reshape(h, w, 4)[..., :3].astype(np.float32), "linear"
    if fmt == R16G16B16A16_UNORM:
        return _raw(path, "<u2", n * 4).reshape(h, w, 4)[..., :3].astype(np.float32) / 65535.0, "srgb"
    if fmt == R32G32B32A32_SFLOAT:
        return _raw(path, "<f4", n * 4).reshape(h, w, 4)[..., :3].astype(np.float32), "linear"
    if fmt == B10G11R11_UFLOAT:
        v = _raw(path, "<u4", n).reshape(h, w)
        return np.stack([_uf(v & 0x7FF, 6), _uf((v >> 11) & 0x7FF, 6), _uf((v >> 22) & 0x3FF, 5)], -1).astype(np.float32), "linear"
    if fmt == E5B9G9R9_UFLOAT:
        v = _raw(path, "<u4", n).reshape(h, w)
        s = 2.0 ** (((v >> 27) & 0x1F).astype(np.float32) - 24.0)
        return np.stack([(v & 0x1FF) * s, ((v >> 9) & 0x1FF) * s, ((v >> 18) & 0x1FF) * s], -1).astype(np.float32), "linear"
    raise ValueError(f"unsupported colour format {fmt}")


def linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def _reinhard(lin):
    lin = np.maximum(lin, 0)
    y = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return linear_to_srgb(lin * ((1.0 / (1.0 + y)))[..., None])


def _pq_to_linear(v):
    m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    p = np.power(np.clip(v, 0, 1), 1.0 / m2)
    return np.power(np.maximum(p - c1, 0) / (c2 - c3 * p), 1.0 / m1)


def to_srgb8(rgb, kind, colorspace=CS_SRGB):
    """Display-referred 8-bit sRGB (what refrakt's post mode sees). Returns (uint8 HxWx3, encoding label)."""
    if kind == "linear":
        if colorspace in (CS_SRGB, CS_SCRGB_LINEAR):
            return (linear_to_srgb(rgb) * 255 + 0.5).astype(np.uint8), "scrgb"
        return (_reinhard(rgb) * 255 + 0.5).astype(np.uint8), "tonemapped"
    if kind == "unorm10" and colorspace == CS_HDR10_PQ:
        lin = _pq_to_linear(rgb) * (10000.0 / 203.0)
        m = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]], np.float32)
        return (_reinhard(lin @ m.T) * 255 + 0.5).astype(np.uint8), "hdr10"
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), "srgb"
