// SPDX-License-Identifier: MIT-0
// Pure CPU helpers (unit tested): pre/post-processing reference paths used by
// the CPU fallback and the bench, plus half-float conversion.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace refrakt::depthd {

// ImageNet normalisation used by Depth Anything V2.
inline constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
inline constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};

uint16_t floatToHalf(float f);
float halfToFloat(uint16_t h);

// RGBA8 (w*h*4) -> planar NCHW float (3*w*h), normalised.
void rgba8ToNchw(const uint8_t* rgba, uint32_t w, uint32_t h, float* out);

// Bilinear resize of RGBA8, pixel-centre aligned (area-ish when downscaling
// by averaging a 2x2 footprint per tap). Used by the bench only.
std::vector<uint8_t> resizeRgba8(const uint8_t* src, uint32_t sw, uint32_t sh, uint32_t dw,
                                 uint32_t dh);

// Temporal range tracker: robust per-frame min/max smoothed over time, so the
// normalised output does not pump. alpha = weight of the new frame.
struct RangeTracker {
  float lo = 0.f, hi = 1.f;
  bool valid = false;
  float alpha = 0.25f;
  void update(float frameLo, float frameHi);
  void reset() { valid = false; }
};

// Scene far/near estimate from the (smoothed) raw range of a disparity-like model
// output: hi/lo when lo is clearly above 0, else 0 (= far content: sky, open
// views; the model drives far things to ~0). Checked on 39 dataset frames with
// real depth (2026-12-10): lo > 0 mostly in interiors (real far/near 3-30; the
// estimate runs ~2-3x high), lo ~0 in most exteriors. Used for fog scene scale,
// with the 2nd/98th percentiles of the raw output (the raw minimum hits ~0 as soon
// as one far texel is in view).
float sceneFarRatio(float lo, float hi);

// Robust range of a buffer: approx q / (1-q) percentiles via histogram (default 1st/99th).
void robustRange(const float* v, size_t n, float& lo, float& hi, float q = 0.01f);

// Normalise (v - lo)/(hi - lo) clamped to 0..1, write halves.
void normalizeToHalf(const float* v, size_t n, float lo, float hi, uint16_t* out);

// Bilinear resize of a float plane, pixel-centre aligned (CPU path: model
// output -> frame size when the model has a fixed input size).
void resizeFloat(const float* src, uint32_t sw, uint32_t sh, float* dst, uint32_t dw, uint32_t dh);

// Model input size from the ONNX input dims (N,C,H,W); <=0 or missing = dynamic.
struct ModelShape {
  uint32_t w = 0, h = 0;
  bool fixed() const { return w && h; }
};
ModelShape shapeFromDims(const int64_t* dims, size_t n);
// Resolution the model runs at for frames of reqW x reqH: the fixed input
// size, else the frame size itself (dynamic models).
void modelSizeFor(const ModelShape& s, uint32_t reqW, uint32_t reqH, uint32_t& mw, uint32_t& mh);

// Smallest multiple of m that is >= 1 and nearest to v.
uint32_t roundToMultiple(uint32_t v, uint32_t m);

}  // namespace refrakt::depthd
