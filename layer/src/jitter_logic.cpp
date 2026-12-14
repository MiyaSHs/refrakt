// SPDX-License-Identifier: MIT-0
// Injector mode, camera jitter policy: see jitter_logic.h.
#include "jitter_logic.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <strings.h>

namespace refrakt::layer::inj {

namespace {
double dot3(const float* a, const float* b) { return double(a[0]) * b[0] + double(a[1]) * b[1] + double(a[2]) * b[2]; }
}  // namespace

bool projOffCentreNdc(const std::array<float, 16>& m, double out[2]) {
  const float* r0 = m.data();
  const float* r1 = m.data() + 4;
  const float* r3 = m.data() + 12;
  const double f2 = dot3(r3, r3);
  if (!(f2 > 1e-8) || !std::isfinite(f2)) return false;
  out[0] = dot3(r0, r3) / f2;
  out[1] = dot3(r1, r3) / f2;
  return std::isfinite(out[0]) && std::isfinite(out[1]);
}

std::array<float, 16> stripOffCentre(const std::array<float, 16>& m, const double off[2]) {
  std::array<float, 16> r = m;
  for (int k = 0; k < 4; ++k) {
    r[k] = float(double(m[k]) - off[0] * double(m[12 + k]));
    r[4 + k] = float(double(m[4 + k]) - off[1] * double(m[12 + k]));
  }
  return r;
}

void offCentreToPx(const double ndc[2], double w, double h, float out[2]) {
  // ndc x' = x + ox -> pixel x' = x + ox * w / 2 (content moves right);
  // D3D ndc y is up, pixel y down: y' = y - oy * h / 2.
  out[0] = float(ndc[0] * w * 0.5);
  out[1] = float(-ndc[1] * h * 0.5);
}

void GameJitterDetector::feed(bool ok, float jx, float jy) {
  s_[next_ * 2] = jx;
  s_[next_ * 2 + 1] = jy;
  ok_[next_] = ok && std::isfinite(jx) && std::isfinite(jy);
  next_ = (next_ + 1) % kWindow;
  n_ = std::min(n_ + 1, kWindow);
  ++stable_;
  // samples of the window
  float xs[kWindow], ys[kWindow];
  size_t m = 0;
  for (size_t i = 0; i < n_; ++i)
    if (ok_[i]) xs[m] = s_[i * 2], ys[m] = s_[i * 2 + 1], ++m;
  if (m < 12) return;  // too few camera frames to decide either way
  float mx[kWindow], my[kWindow];
  std::copy(xs, xs + m, mx);
  std::copy(ys, ys + m, my);
  std::nth_element(mx, mx + m / 2, mx + m);
  std::nth_element(my, my + m / 2, my + m);
  const float medx = mx[m / 2], medy = my[m / 2];
  // distinct positions (0.01 px grid) and spread, among sub-pixel samples around the median
  int32_t q[kWindow];
  size_t sub = 0, distinct = 0;
  float lo[2] = {1e9f, 1e9f}, hi[2] = {-1e9f, -1e9f};
  for (size_t i = 0; i < m; ++i) {
    if (std::fabs(xs[i] - medx) >= 1.0f || std::fabs(ys[i] - medy) >= 1.0f) continue;
    ++sub;
    lo[0] = std::min(lo[0], xs[i]), hi[0] = std::max(hi[0], xs[i]);
    lo[1] = std::min(lo[1], ys[i]), hi[1] = std::max(hi[1], ys[i]);
    const int32_t k = int32_t(std::lround(xs[i] * 100.0f)) * 4096 + int32_t(std::lround(ys[i] * 100.0f));
    bool seen = false;
    for (size_t j = 0; j < distinct && !seen; ++j) seen = q[j] == k;
    if (!seen) q[distinct++] = k;
  }
  const float spread = std::max(hi[0] - lo[0], hi[1] - lo[1]);
  const bool evidence = sub * 10 >= m * 9 && distinct >= 4 && spread >= 0.1f;
  const bool constant = distinct <= 1;
  if (!detected_ && evidence) {
    detected_ = true;
    quiet_ = 0;
    stable_ = 0;
  } else if (detected_ && constant) {
    // the window turned constant: the game stopped jittering (TAA switched off)
    if (++quiet_ >= kWindow) {
      detected_ = false;
      stable_ = 0;
    }
  } else if (detected_) {
    quiet_ = 0;
  }
  if (evidence) phases_ = uint32_t(std::clamp<size_t>(distinct, 2, 64));
  if (!detected_) phases_ = 0;
}

uint32_t jitterPhasesForScale(double scale) {
  if (!(scale >= 1.0) || !std::isfinite(scale)) scale = 1.0;
  return uint32_t(std::clamp(std::lround(8.0 * scale * scale), 8L, 64L));
}

JitterMode parseJitterMode(const char* s) {
  if (!s || !*s || strcasecmp(s, "auto") == 0) return JitterMode::Auto;
  for (const char* on : {"on", "1", "true", "yes"})
    if (strcasecmp(s, on) == 0) return JitterMode::On;
  return JitterMode::Off;
}

bool jitterGate(const JitterGateIn& in, const char** why) {
  const char* w = "active";
  bool on = false;
  if (in.mode == JitterMode::Off) w = "off (engine_jitter = off)";
  else if (in.connects) w = "off (online: the game connects to a server)";
  else if (in.gameJitter) w = "off (the game jitters itself; its jitter is passed on)";
  else if (in.gameTemporalAa) w = "off (the game's own AA is temporal)";
  else if (in.mode == JitterMode::Auto && !in.temporalConsumer) w = "off (no temporal effect in the chain)";
  else if (!in.toggle) w = "off (toggle file)";
  else if (!in.cameraFound) w = "waiting (engine camera not found)";
  else on = true;
  if (why) *why = w;
  return on;
}

}  // namespace refrakt::layer::inj
