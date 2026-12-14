// SPDX-License-Identifier: MIT-0
#include "depth_math.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace refrakt::depthd {

uint16_t floatToHalf(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = int32_t((x >> 23) & 0xff) - 127 + 15;
  uint32_t mant = x & 0x7fffffu;
  if (((x >> 23) & 0xff) == 0xff) return uint16_t(sign | 0x7c00u | (mant ? 0x200u : 0u));
  if (exp >= 31) return uint16_t(sign | 0x7c00u);
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    mant |= 0x800000u;
    uint32_t shift = uint32_t(14 - exp);
    uint32_t h = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1u))) ++h;
    return uint16_t(sign | h);
  }
  uint32_t h = (uint32_t(exp) << 10) | (mant >> 13);
  uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;  // may carry into exponent: correct
  return uint16_t(sign | h);
}

float halfToFloat(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1f;
  uint32_t mant = h & 0x3ffu;
  uint32_t x;
  if (exp == 0) {
    if (mant == 0) {
      x = sign;
    } else {
      int e = -1;
      do { ++e; mant <<= 1; } while (!(mant & 0x400u));
      x = sign | (uint32_t(127 - 15 - e) << 23) | ((mant & 0x3ffu) << 13);
    }
  } else if (exp == 31) {
    x = sign | 0x7f800000u | (mant << 13);
  } else {
    x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

void rgba8ToNchw(const uint8_t* rgba, uint32_t w, uint32_t h, float* out) {
  const size_t plane = size_t(w) * h;
  for (size_t i = 0; i < plane; ++i) {
    for (int c = 0; c < 3; ++c)
      out[c * plane + i] = (float(rgba[i * 4 + c]) * (1.f / 255.f) - kMean[c]) / kStd[c];
  }
}

std::vector<uint8_t> resizeRgba8(const uint8_t* src, uint32_t sw, uint32_t sh, uint32_t dw,
                                 uint32_t dh) {
  std::vector<uint8_t> dst(size_t(dw) * dh * 4);
  const float sx = float(sw) / float(dw), sy = float(sh) / float(dh);
  // Box filter over the source footprint (exact area average with integer taps).
  for (uint32_t y = 0; y < dh; ++y) {
    uint32_t y0 = uint32_t(std::floor(y * sy)), y1 = std::max(y0 + 1, uint32_t(std::ceil((y + 1) * sy)));
    y1 = std::min(y1, sh);
    for (uint32_t x = 0; x < dw; ++x) {
      uint32_t x0 = uint32_t(std::floor(x * sx)), x1 = std::max(x0 + 1, uint32_t(std::ceil((x + 1) * sx)));
      x1 = std::min(x1, sw);
      uint32_t acc[4] = {0, 0, 0, 0}, n = 0;
      for (uint32_t yy = y0; yy < y1; ++yy)
        for (uint32_t xx = x0; xx < x1; ++xx) {
          const uint8_t* p = src + (size_t(yy) * sw + xx) * 4;
          for (int c = 0; c < 4; ++c) acc[c] += p[c];
          ++n;
        }
      uint8_t* d = dst.data() + (size_t(y) * dw + x) * 4;
      for (int c = 0; c < 4; ++c) d[c] = uint8_t((acc[c] + n / 2) / std::max(n, 1u));
    }
  }
  return dst;
}

void resizeFloat(const float* src, uint32_t sw, uint32_t sh, float* dst, uint32_t dw, uint32_t dh) {
  for (uint32_t y = 0; y < dh; ++y) {
    float fy = std::clamp((y + 0.5f) * float(sh) / float(dh) - 0.5f, 0.f, float(sh - 1));
    uint32_t y0 = uint32_t(fy), y1 = std::min(y0 + 1, sh - 1);
    float ay = fy - float(y0);
    for (uint32_t x = 0; x < dw; ++x) {
      float fx = std::clamp((x + 0.5f) * float(sw) / float(dw) - 0.5f, 0.f, float(sw - 1));
      uint32_t x0 = uint32_t(fx), x1 = std::min(x0 + 1, sw - 1);
      float ax = fx - float(x0);
      const float a = src[size_t(y0) * sw + x0], b = src[size_t(y0) * sw + x1];
      const float c = src[size_t(y1) * sw + x0], d = src[size_t(y1) * sw + x1];
      dst[size_t(y) * dw + x] = (a + (b - a) * ax) * (1.f - ay) + (c + (d - c) * ax) * ay;
    }
  }
}

ModelShape shapeFromDims(const int64_t* dims, size_t n) {
  ModelShape s;
  if (n == 4 && dims[2] > 0 && dims[3] > 0 && dims[2] <= 16384 && dims[3] <= 16384) {
    s.h = uint32_t(dims[2]);
    s.w = uint32_t(dims[3]);
  }
  return s;
}

void modelSizeFor(const ModelShape& s, uint32_t reqW, uint32_t reqH, uint32_t& mw, uint32_t& mh) {
  mw = s.fixed() ? s.w : reqW;
  mh = s.fixed() ? s.h : reqH;
}

void RangeTracker::update(float frameLo, float frameHi) {
  if (!std::isfinite(frameLo) || !std::isfinite(frameHi)) return;
  if (!valid) {
    lo = frameLo;
    hi = frameHi;
    valid = true;
  } else {
    lo += alpha * (frameLo - lo);
    hi += alpha * (frameHi - hi);
  }
  if (hi - lo < 1e-6f) hi = lo + 1e-6f;
}

float sceneFarRatio(float lo, float hi) {
  if (!std::isfinite(lo) || !std::isfinite(hi) || !(hi > 0.f) || !(lo > hi * 0.002f)) return 0.f;
  return hi / lo;
}

void robustRange(const float* v, size_t n, float& lo, float& hi, float q) {
  if (n == 0) { lo = 0; hi = 1; return; }
  float mn = v[0], mx = v[0];
  for (size_t i = 1; i < n; ++i) { mn = std::min(mn, v[i]); mx = std::max(mx, v[i]); }
  if (!(mx > mn)) { lo = mn; hi = mn + 1e-6f; return; }
  constexpr int kBins = 1024;
  uint32_t hist[kBins] = {};
  const float scale = float(kBins - 1) / (mx - mn);
  for (size_t i = 0; i < n; ++i) ++hist[int((v[i] - mn) * scale)];
  const size_t cut = size_t(double(n) * std::clamp(double(q), 0.0, 0.49));
  const size_t cutLo = cut, cutHi = n - cut;
  size_t acc = 0;
  int bl = 0, bh = kBins - 1;
  for (int b = 0; b < kBins; ++b) { acc += hist[b]; if (acc > cutLo) { bl = b; break; } }
  acc = 0;
  for (int b = 0; b < kBins; ++b) { acc += hist[b]; if (acc >= cutHi) { bh = b; break; } }
  lo = mn + float(bl) / scale;
  hi = mn + float(bh + 1) / scale;
  if (hi - lo < 1e-6f) hi = lo + 1e-6f;
}

void normalizeToHalf(const float* v, size_t n, float lo, float hi, uint16_t* out) {
  const float inv = 1.f / std::max(hi - lo, 1e-6f);
  for (size_t i = 0; i < n; ++i) out[i] = floatToHalf(std::clamp((v[i] - lo) * inv, 0.f, 1.f));
}

uint32_t roundToMultiple(uint32_t v, uint32_t m) {
  if (m == 0) return v;
  uint32_t r = (v + m / 2) / m * m;
  return r == 0 ? m : r;
}

}  // namespace refrakt::depthd
