// SPDX-License-Identifier: MIT-0
// CPU reference of shaders/hud_update.comp + hud_refine.comp per-pixel logic
// (pure, unit tested). The mask is computed at full frame resolution with no
// dilation: the "on" core is pixel-exact, and a feathered rim (anti-aliased
// glyph edges, soft shadows) gets a partial weight from how much less the pixel
// changes than the scene next to it while the camera moves:
// F = a*H + (1-a)*S  =>  |dF| = (1-a)|dS|  =>  a ~ 1 - |dF_p| / |dS_nearby|.
#pragma once
#include <algorithm>
#include <cmath>

namespace refrakt::analysis {

struct HudParams {
  float rate = 1.0f / 30.0f;  // confidence gain per static+moving frame (N = 30 frames)
  float decay = 0.25f;        // confidence loss per changed frame
  float diffThresh = 0.02f;   // luma change counted as "changed"
  float moveLo = 0.05f;       // fraction of changed pixels: frame starts counting as moving
  float moveHi = 0.20f;       // ... fully moving
  float edgeLo = 0.04f;       // local contrast EMA: flat
  float edgeHi = 0.15f;       // ... strong edge (text, icons)
  float onT = 0.75f;          // hysteresis on threshold
  float offT = 0.35f;         // hysteresis off threshold
  float flatCap = 0.6f;       // flat static pixels never exceed this (must be < onT)
  float edgeRate = 0.1f;      // contrast EMA rate
  // feathered rim (hud_refine.comp)
  float chgRate = 0.1f;       // EMA rate of a pixel's luma change on moving frames
  float refMin = 0.02f;       // scene change EMA needed nearby before a rim alpha is measured
  float alphaRate = 0.15f;    // EMA rate of the rim alpha estimate
  float rimLo = 0.15f;        // rim alpha below this -> 0 (noise floor)
  float rimHi = 0.85f;        // ... above this -> 1
  int rimRadius = 2;          // rim pixels lie within this many px of the core (no wider)
  int refRadius = 4;          // scene change is sampled this far out
  // flat static pixels with core on two opposite sides within fillRadius (glyph
  // interiors) are filled; fillConf: static confidence they need (flat ones cap at flatCap)
  int fillRadius = 8;
  float fillConf = 0.55f;
};

// Fill rule of hud_refine.comp: core left+right or up+down within fillRadius.
inline bool hudEnclosed(const HudParams& pc, float conf, bool left, bool right, bool up, bool down) {
  return conf >= pc.fillConf && ((left && right) || (up && down));
}

struct HudPixel {
  float prevL = 0, conf = 0, edgeEma = 0, on = 0;
};

inline float smoothstepf(float e0, float e1, float x) {
  const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

inline float hudConfStep(const HudParams& pc, float conf, float d, float edgeW, float moving) {
  const float staticEv = 1.0f - smoothstepf(pc.diffThresh * 0.5f, pc.diffThresh, d);
  if (staticEv > 0.5f) {
    const float cap = pc.flatCap + (1.0f - pc.flatCap) * edgeW;
    const float gain = 0.2f + 0.8f * edgeW;
    conf = std::min(conf + pc.rate * moving * gain, std::max(cap, conf - pc.decay));
  } else {
    conf -= pc.decay;
  }
  return std::clamp(conf, 0.0f, 1.0f);
}

// One frame for one pixel. L = luma, contrast = 3x3 max-min, changedFrac = fraction
// of changed pixels of the previous frame. Returns whether this pixel changed.
inline bool hudPixelStep(const HudParams& pc, HudPixel& s, float L, float contrast,
                         float changedFrac, bool first) {
  if (first) {
    s = {L, 0, contrast, 0};
    return false;
  }
  const float d = std::fabs(L - s.prevL);
  const float moving = smoothstepf(pc.moveLo, pc.moveHi, changedFrac);
  const float edgeEma = s.edgeEma + (contrast - s.edgeEma) * pc.edgeRate;
  const float edgeW = smoothstepf(pc.edgeLo, pc.edgeHi, edgeEma);
  const float conf = hudConfStep(pc, s.conf, d, edgeW, moving);
  const float on = s.on > 0.5f ? (conf > pc.offT ? 1.0f : 0.0f) : (conf > pc.onT ? 1.0f : 0.0f);
  s = {L, conf, edgeEma, on};
  return d > pc.diffThresh;
}

// Change EMA of a pixel (|dL| on moving frames only; held while the view is still).
inline float hudChgStep(const HudParams& pc, float chg, float d, float moving) {
  return chg + (d - chg) * pc.chgRate * moving;
}

struct HudRim {
  float mask = 0, alpha = 0;  // output weight, alpha state (EMA)
};
// One pixel of the refine pass. on: hysteresis core here; nearCore: a core pixel
// within rimRadius; chg: this pixel's change EMA; ref: largest change EMA of the
// non-core samples refRadius away (the scene next to it); alphaPrev: state.
inline HudRim hudRimStep(const HudParams& pc, bool on, bool nearCore, float chg, float ref, float alphaPrev) {
  if (on) return {1.0f, 1.0f};
  if (!nearCore) return {0.0f, 0.0f};
  float a = alphaPrev;
  if (ref > pc.refMin) {
    const float est = std::clamp(1.0f - chg / ref, 0.0f, 1.0f);
    a += (est - a) * pc.alphaRate;
  }
  return {smoothstepf(pc.rimLo, pc.rimHi, a), a};
}

}  // namespace refrakt::analysis
