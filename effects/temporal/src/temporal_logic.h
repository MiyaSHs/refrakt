// SPDX-License-Identifier: MIT-0
// Pure (Vulkan-free) logic of the temporal effects: parameters, push-constant
// packing, history reset decisions and CPU reference versions of the shader
// math (used by the unit tests to keep shader and host in agreement).
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace refrakt::temporal {

// ---- push constants (must match shaders/temporal_common.glsl) ----------------
enum PushFlags : uint32_t {
  kFlagReset      = 1u << 0,  // ignore history this frame
  kFlagHasMotion  = 1u << 1,
  kFlagHasConf    = 1u << 2,
  kFlagHasHud     = 1u << 3,
  kFlagHudBypass  = 1u << 4,
  kFlagSharpen    = 1u << 5,  // resolve pass only
  kFlagDepthDilate = 1u << 6, // depth bound + depth dilation of the motion vectors
  kFlagRefine     = 1u << 7,  // taa: +-1 px history-alignment search around the reprojection
  kResolveAlphaWeight = 1u << 6,  // resolve pass only: history alpha = weight used; sharpen x it
  kDebugShift     = 8u,       // bits 8..11: debug view (0 = off)
  kDebugMask      = 0xFu << kDebugShift,
};

struct alignas(4) TemporalPush {     // 48 bytes
  float size[2];
  float invSize[2];
  uint32_t frame;
  uint32_t flags;
  float p[8];                         // effect specific, see paramSlots()
};
static_assert(sizeof(TemporalPush) == 56);

struct alignas(4) ResolvePush {      // 24 bytes
  float size[2];
  float invSize[2];
  float sharpen;                      // 0..1
  uint32_t flags;
};
static_assert(sizeof(ResolvePush) == 24);

// ---- parameters ---------------------------------------------------------------
enum class Kind { Taa, Stabilize };

struct ParamSpec {
  const char* name; int type;   // 0 Float, 1 Int, 2 Bool (matches ParamDesc::Type order)
  float def, min, max; const char* label;
};

const std::vector<ParamSpec>& paramSpecs(Kind);

// Motion profile (taa): picked per frame from the motion provider's source.
// Exact = engine camera reprojection; Estimated = optical flow / block matching.
enum class MotionProfile { Estimated, Exact };

class ParamBlock {
 public:
  explicit ParamBlock(Kind k);
  // Clamps to [min,max]; Int/Bool are rounded. Returns false for unknown names.
  // Marks the param explicit: explicit values win over the motion profile.
  bool set(std::string_view name, float v);
  // Effective value: explicit value, else the profile default, else the spec default.
  float get(std::string_view name) const;   // NaN-free; unknown -> 0
  bool isExplicit(std::string_view name) const;
  // taa Exact profile (GT-scored 2026-12-10, exact motion): history_weight 0.6,
  // sharpen_strength 0.5, velocity_falloff 0, motion_refine off.
  void setProfile(MotionProfile p) { profile_ = p; }
  MotionProfile profile() const { return profile_; }
  Kind kind() const { return kind_; }
  // Fills TemporalPush.p[] and returns the param-derived flags
  // (hud bypass, debug view); provider/reset flags are added by the caller.
  uint32_t pack(float out[8]) const;
  bool sharpenEnabled() const;
  float sharpenAmount() const;
 private:
  int index(std::string_view name) const;
  Kind kind_;
  std::vector<float> v_;
  std::vector<bool> explicit_;
  MotionProfile profile_ = MotionProfile::Estimated;
};
// MotionSource (refrakt/provider.h, as int) -> taa profile.
MotionProfile profileForSource(int motionSource);

// ---- history bookkeeping --------------------------------------------------------
// Tracks the ping-pong pair and decides when history must be discarded.
class HistoryTracker {
 public:
  struct Input {
    uint64_t frameIndex;
    uint32_t width, height;
    uint64_t imageGeneration;   // changes whenever the backing history images change
    bool sceneCut;
  };
  struct Decision {
    bool reset;        // shader must ignore history
    uint32_t readIdx;  // history image holding last frame's result
    uint32_t writeIdx; // history image to write this frame
  };
  Decision begin(const Input& in);
  void forceReset() { forced_ = true; }
  bool initialised() const { return have_; }
 private:
  bool have_ = false, forced_ = true;
  uint64_t lastFrame_ = 0, lastGen_ = 0;
  uint32_t w_ = 0, h_ = 0, parity_ = 0;
};

// ---- CPU reference of shader math ----------------------------------------------
struct V3 { float x, y, z; };
V3 rgbToYCoCg(V3 c);
V3 yCoCgToRgb(V3 c);
// Catmull-Rom weights for fractional position t in [0,1) for taps -1,0,1,2.
std::array<float, 4> catmullRomWeights(float t);
// Clip point h toward the box middle so it lies inside [lo,hi].
V3 clipToBox(V3 h, V3 lo, V3 hi);
// History weight for TAA (0 = take current frame only).
float taaHistoryWeight(float maxWeight, float confidence, float confPower,
                       bool reset, bool offscreen, float hud, bool hudBypass);
// Luma-weighted blend (suppresses flicker from bright outliers).
V3 lumaWeightedBlend(V3 curYCoCg, V3 histYCoCg, float historyWeight);
// Depth dilation (temporal_common.glsl dilatedMotionUv): index 0..8 (row-major 3x3,
// 4 = centre) of the sample whose motion is used. inverse depth, larger = nearer; a
// neighbour wins only if nearer than centre + eps (first one on ties).
int dilatePick(const std::array<float, 9>& invDepth, float eps = 0.01f);
// Whether the depth dilation runs: param depth_dilate, overridden by the env value
// REFRAKT_TEMPORAL_DEPTH_DILATE ("0"/"1"; nullptr = no override), and depth present.
bool depthDilateOn(float param, const char* env, bool haveDepth);
// Stabiliser history weight from luma difference.
float stabilizeWeight(float strength, float threshold, float lumaDiff,
                      bool reset, float hud, bool hudBypass);

}  // namespace refrakt::temporal
