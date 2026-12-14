// SPDX-License-Identifier: MIT-0
#include "temporal_logic.h"

#include <algorithm>
#include <cmath>

namespace refrakt::temporal {

namespace {
// type: 0 Float, 1 Int, 2 Bool
// Function-local statics: safe to use from other TUs' static initialisers.
const std::vector<ParamSpec>& taaSpecs() {
  static const std::vector<ParamSpec> v = {
  {"history_weight",   0, 0.90f, 0.0f, 0.98f, "History weight"},
  {"clamp_gamma",      0, 1.0f,  0.5f, 3.0f,  "Clamp width (sigma)"},
  {"confidence_power", 0, 1.0f,  0.25f, 4.0f, "Motion confidence power"},
  {"motion_scale",     0, 1.0f,  -4.0f, 4.0f, "Motion vector scale"},
  {"hud_bypass",       2, 1.0f,  0.0f, 1.0f,  "HUD bypasses history"},
  {"sharpen",          2, 1.0f,  0.0f, 1.0f,  "Sharpen after TAA"},
  {"sharpen_strength", 0, 0.35f, 0.0f, 1.0f,  "Sharpen strength"},
  {"debug",            1, 0.0f,  0.0f, 3.0f,  "Debug view (1 conf, 2 weight, 3 motion)"},
  {"depth_dilate",     2, 1.0f,  0.0f, 1.0f,  "Dilate motion at depth edges (if depth is live)"},
  {"velocity_falloff", 0, 48.0f, 0.0f, 256.0f, "History halves at this motion (px/frame, 0 off)"},
  {"edge_reject",      0, 2.0f,  0.0f, 16.0f, "Motion-edge history rejection (px, 0 off)"},
  {"motion_refine",    2, 1.0f,  0.0f, 1.0f,  "Refine the reprojection by +-1 px (history alignment)"},
  {"align_reject",     0, 1.0f,  0.0f, 8.0f,  "Drop history when the aligned history still mismatches (x contrast, 0 off)"},
  };
  return v;
}
const std::vector<ParamSpec>& stabSpecs() {
  static const std::vector<ParamSpec> v = {
  {"strength",     0, 0.70f, 0.0f, 0.95f,  "Strength"},
  {"threshold",    0, 0.04f, 0.005f, 0.25f, "Change threshold (luma)"},
  {"use_motion",   2, 1.0f,  0.0f, 1.0f,   "Use motion vectors if available"},
  {"motion_scale", 0, 1.0f,  -4.0f, 4.0f,  "Motion vector scale"},
  {"hud_bypass",   2, 1.0f,  0.0f, 1.0f,   "HUD bypasses history"},
  {"debug",        1, 0.0f,  0.0f, 2.0f,   "Debug view (1 weight, 2 diff)"},
  {"depth_dilate", 2, 1.0f,  0.0f, 1.0f,   "Dilate motion at depth edges (if depth is live)"},
  };
  return v;
}
inline float sat(float v) { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep(float a, float b, float x) {
  float t = sat((x - a) / (b - a));
  return t * t * (3.0f - 2.0f * t);
}
}  // namespace

const std::vector<ParamSpec>& paramSpecs(Kind k) { return k == Kind::Taa ? taaSpecs() : stabSpecs(); }

ParamBlock::ParamBlock(Kind k) : kind_(k) {
  for (const auto& s : paramSpecs(k)) v_.push_back(s.def);
  explicit_.assign(v_.size(), false);
}

namespace {
struct ProfileDefault { const char* name; float v; };
// taa with exact (engine) motion: less history + more sharpen keeps detail; no
// velocity falloff and no +-1 px refine (exact vectors need neither).
const ProfileDefault kExactTaa[] = {
  {"history_weight", 0.6f}, {"sharpen_strength", 0.5f}, {"velocity_falloff", 0.0f}, {"motion_refine", 0.0f},
};
}  // namespace

MotionProfile profileForSource(int motionSource) {
  return motionSource == 4 ? MotionProfile::Exact : MotionProfile::Estimated;  // kMotionEngine
}

bool ParamBlock::isExplicit(std::string_view name) const {
  int i = index(name);
  return i >= 0 && explicit_[size_t(i)];
}

int ParamBlock::index(std::string_view name) const {
  const auto& s = paramSpecs(kind_);
  for (size_t i = 0; i < s.size(); ++i)
    if (name == s[i].name) return int(i);
  return -1;
}

bool ParamBlock::set(std::string_view name, float v) {
  int i = index(name);
  if (i < 0) return false;
  const auto& s = paramSpecs(kind_)[size_t(i)];
  if (!std::isfinite(v)) v = s.def;
  if (s.type != 0) v = std::round(v);
  v_[size_t(i)] = std::clamp(v, s.min, s.max);
  explicit_[size_t(i)] = true;
  return true;
}

float ParamBlock::get(std::string_view name) const {
  int i = index(name);
  if (i < 0) return 0.0f;
  if (!explicit_[size_t(i)] && kind_ == Kind::Taa && profile_ == MotionProfile::Exact)
    for (const auto& d : kExactTaa)
      if (name == d.name) return d.v;
  return v_[size_t(i)];
}

uint32_t ParamBlock::pack(float out[8]) const {
  for (int i = 0; i < 8; ++i) out[i] = 0.0f;
  uint32_t flags = 0;
  if (get("hud_bypass") > 0.5f) flags |= kFlagHudBypass;
  flags |= (uint32_t(get("debug")) << kDebugShift) & kDebugMask;
  if (kind_ == Kind::Taa) {
    out[0] = get("history_weight");
    out[1] = get("clamp_gamma");
    out[2] = get("confidence_power");
    out[3] = get("motion_scale");
    out[4] = get("velocity_falloff");
    out[5] = get("edge_reject");
    out[6] = get("align_reject");
    if (get("motion_refine") > 0.5f) flags |= kFlagRefine;
  } else {
    out[0] = get("strength");
    out[1] = get("threshold");
    out[2] = get("use_motion");
    out[3] = get("motion_scale");
  }
  return flags;
}

bool ParamBlock::sharpenEnabled() const {
  return kind_ == Kind::Taa && get("sharpen") > 0.5f && get("sharpen_strength") > 0.0f;
}
float ParamBlock::sharpenAmount() const { return sharpenEnabled() ? get("sharpen_strength") : 0.0f; }

HistoryTracker::Decision HistoryTracker::begin(const Input& in) {
  bool reset = forced_ || !have_ || in.sceneCut || in.width != w_ || in.height != h_ ||
               in.imageGeneration != lastGen_ || in.frameIndex != lastFrame_ + 1;
  if (reset) parity_ = 0;
  Decision d{reset, parity_, parity_ ^ 1u};
  parity_ ^= 1u;   // this frame's write becomes next frame's read
  have_ = true; forced_ = false;
  lastFrame_ = in.frameIndex; lastGen_ = in.imageGeneration;
  w_ = in.width; h_ = in.height;
  return d;
}

V3 rgbToYCoCg(V3 c) {
  return {0.25f * c.x + 0.5f * c.y + 0.25f * c.z,
          0.5f * c.x - 0.5f * c.z,
          -0.25f * c.x + 0.5f * c.y - 0.25f * c.z};
}
V3 yCoCgToRgb(V3 c) {
  float t = c.x - c.z;
  return {t + c.y, c.x + c.z, t - c.y};
}

std::array<float, 4> catmullRomWeights(float t) {
  float t2 = t * t, t3 = t2 * t;
  return {-0.5f * t3 + t2 - 0.5f * t,
          1.5f * t3 - 2.5f * t2 + 1.0f,
          -1.5f * t3 + 2.0f * t2 + 0.5f * t,
          0.5f * t3 - 0.5f * t2};
}

V3 clipToBox(V3 h, V3 lo, V3 hi) {
  // Scale (h - mid) so the point lands on the box surface if it is outside.
  float ext[3] = {std::max((hi.x - lo.x) * 0.5f, 1e-6f), std::max((hi.y - lo.y) * 0.5f, 1e-6f),
                  std::max((hi.z - lo.z) * 0.5f, 1e-6f)};
  float mid[3] = {(hi.x + lo.x) * 0.5f, (hi.y + lo.y) * 0.5f, (hi.z + lo.z) * 0.5f};
  float r[3] = {h.x - mid[0], h.y - mid[1], h.z - mid[2]};
  float m = std::max({std::fabs(r[0]) / ext[0], std::fabs(r[1]) / ext[1], std::fabs(r[2]) / ext[2]});
  if (m <= 1.0f) return h;
  return {mid[0] + r[0] / m, mid[1] + r[1] / m, mid[2] + r[2] / m};
}

float taaHistoryWeight(float maxWeight, float confidence, float confPower, bool reset,
                       bool offscreen, float hud, bool hudBypass) {
  if (reset || offscreen) return 0.0f;
  float w = maxWeight * std::pow(sat(confidence), confPower);
  if (hudBypass) w *= 1.0f - sat(hud);
  return sat(w);
}

V3 lumaWeightedBlend(V3 cur, V3 hist, float w) {
  float wc = (1.0f - w) / (1.0f + std::max(cur.x, 0.0f));
  float wh = w / (1.0f + std::max(hist.x, 0.0f));
  float s = wc + wh;
  if (s <= 0.0f) return cur;
  return {(cur.x * wc + hist.x * wh) / s, (cur.y * wc + hist.y * wh) / s,
          (cur.z * wc + hist.z * wh) / s};
}

float stabilizeWeight(float strength, float threshold, float diff, bool reset, float hud,
                      bool hudBypass) {
  if (reset) return 0.0f;
  float w = strength * (1.0f - smoothstep(threshold * 0.5f, threshold, diff));
  if (hudBypass) w *= 1.0f - sat(hud);
  return sat(w);
}

int dilatePick(const std::array<float, 9>& d, float eps) {
  int best = 4;
  float bestD = d[4] + eps;
  for (int i = 0; i < 9; ++i) {
    if (i == 4) continue;
    if (d[size_t(i)] > bestD) {
      bestD = d[size_t(i)];
      best = i;
    }
  }
  return best;
}

bool depthDilateOn(float param, const char* env, bool haveDepth) {
  if (!haveDepth) return false;
  if (env && (env[0] == '0' || env[0] == '1')) return env[0] == '1';
  return param > 0.5f;
}

}  // namespace refrakt::temporal
