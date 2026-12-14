// SPDX-License-Identifier: MIT-0
// Unit tests for the pure logic of the temporal effects.
#include "temporal_logic.h"

#include <cmath>
#include <cstdio>

using namespace refrakt::temporal;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
static bool near(float a, float b, float e = 1e-5f) { return std::fabs(a - b) <= e; }

int main() {
  // YCoCg round trip
  for (V3 c : {V3{0, 0, 0}, V3{1, 1, 1}, V3{0.2f, 0.7f, 0.1f}, V3{1, 0, 0.5f}}) {
    V3 r = yCoCgToRgb(rgbToYCoCg(c));
    CHECK(near(r.x, c.x) && near(r.y, c.y) && near(r.z, c.z));
  }
  CHECK(near(rgbToYCoCg({0.5f, 0.5f, 0.5f}).y, 0) && near(rgbToYCoCg({0.5f, 0.5f, 0.5f}).z, 0));

  // Catmull-Rom weights: partition of unity, interpolating at t=0
  for (float t = 0; t < 1; t += 0.125f) {
    auto w = catmullRomWeights(t);
    CHECK(near(w[0] + w[1] + w[2] + w[3], 1.0f));
  }
  auto w0 = catmullRomWeights(0);
  CHECK(near(w0[1], 1) && near(w0[0], 0) && near(w0[2], 0) && near(w0[3], 0));

  // Box clipping
  V3 lo{0, -0.1f, -0.1f}, hi{0.5f, 0.1f, 0.1f};
  V3 in{0.3f, 0, 0};
  V3 r = clipToBox(in, lo, hi);
  CHECK(near(r.x, 0.3f));
  r = clipToBox({1.25f, 0, 0}, lo, hi);       // outside along x
  CHECK(near(r.x, 0.5f) && near(r.y, 0));
  r = clipToBox({0.25f, 0.4f, 0}, lo, hi);    // outside along co -> clip to surface
  CHECK(near(r.y, 0.1f) && near(r.x, 0.25f));

  // History weights
  CHECK(near(taaHistoryWeight(0.9f, 1, 1, false, false, 0, true), 0.9f));
  CHECK(taaHistoryWeight(0.9f, 1, 1, true, false, 0, true) == 0);
  CHECK(taaHistoryWeight(0.9f, 1, 1, false, true, 0, true) == 0);
  CHECK(taaHistoryWeight(0.9f, 1, 1, false, false, 1, true) == 0);       // HUD bypass
  CHECK(near(taaHistoryWeight(0.9f, 1, 1, false, false, 1, false), 0.9f));
  CHECK(taaHistoryWeight(0.9f, 0.5f, 2, false, false, 0, true) <
        taaHistoryWeight(0.9f, 0.5f, 1, false, false, 0, true));

  // Luma-weighted blend: w=0 -> current, equal inputs -> unchanged, bright outlier damped
  V3 a{0.2f, 0.01f, 0.02f}, b{0.6f, 0, 0};
  CHECK(near(lumaWeightedBlend(a, b, 0).x, a.x));
  CHECK(near(lumaWeightedBlend(a, a, 0.7f).y, a.y));
  float lin = 0.5f * 0.2f + 0.5f * 0.6f;
  CHECK(lumaWeightedBlend(a, b, 0.5f).x < lin);

  // Stabiliser: small change keeps history, big change passes through
  CHECK(near(stabilizeWeight(0.7f, 0.04f, 0.0f, false, 0, true), 0.7f));
  CHECK(stabilizeWeight(0.7f, 0.04f, 0.2f, false, 0, true) == 0);
  CHECK(stabilizeWeight(0.7f, 0.04f, 0.0f, true, 0, true) == 0);

  // Params
  ParamBlock tp(Kind::Taa);
  CHECK(near(tp.get("history_weight"), 0.9f));
  CHECK(tp.set("history_weight", 5) && near(tp.get("history_weight"), 0.98f));
  CHECK(!tp.set("nope", 1));
  CHECK(tp.set("debug", 2.4f) && tp.get("debug") == 2);
  CHECK(tp.sharpenEnabled() && near(tp.sharpenAmount(), 0.35f));  // on by default (GT-scored, 2026-12-10)
  tp.set("sharpen", 0);
  CHECK(!tp.sharpenEnabled());
  float p[8];
  uint32_t f = tp.pack(p);
  CHECK((f & kFlagHudBypass) && ((f & kDebugMask) >> kDebugShift) == 2);
  CHECK(near(p[0], 0.98f) && near(p[1], 1.0f) && near(p[4], 48.0f) && near(p[5], 2.0f));
  CHECK(f & kFlagRefine);
  tp.set("motion_refine", 0);
  CHECK(!(tp.pack(p) & kFlagRefine));
  tp.set("hud_bypass", 0);
  CHECK(!(tp.pack(p) & kFlagHudBypass));
  // Motion profile: exact (engine) motion changes unset taa params only.
  ParamBlock pp(Kind::Taa);
  CHECK(profileForSource(4) == MotionProfile::Exact && profileForSource(1) == MotionProfile::Estimated);
  pp.setProfile(MotionProfile::Exact);
  CHECK(near(pp.get("history_weight"), 0.6f) && near(pp.get("sharpen_strength"), 0.5f));
  CHECK(near(pp.get("velocity_falloff"), 0.0f) && pp.get("motion_refine") == 0.0f);
  CHECK(!(pp.pack(p) & kFlagRefine) && near(p[0], 0.6f));
  pp.set("history_weight", 0.8f);  // explicit ini value wins
  CHECK(pp.isExplicit("history_weight") && near(pp.get("history_weight"), 0.8f));
  pp.setProfile(MotionProfile::Estimated);
  CHECK(near(pp.get("sharpen_strength"), 0.35f) && near(pp.get("velocity_falloff"), 48.0f));
  ParamBlock sp(Kind::Stabilize);
  CHECK(!sp.sharpenEnabled() && near(sp.get("strength"), 0.7f));
  CHECK(sp.set("threshold", std::nanf("")) && near(sp.get("threshold"), 0.04f));

  // History tracker
  HistoryTracker h;
  auto d = h.begin({10, 100, 50, 1, false});
  CHECK(d.reset && d.readIdx != d.writeIdx);
  uint32_t lastWrite = d.writeIdx;
  d = h.begin({11, 100, 50, 1, false});
  CHECK(!d.reset && d.readIdx == lastWrite);
  lastWrite = d.writeIdx;
  d = h.begin({12, 100, 50, 1, false});
  CHECK(!d.reset && d.readIdx == lastWrite);
  CHECK(h.begin({13, 100, 50, 1, true}).reset);     // scene cut
  CHECK(!h.begin({14, 100, 50, 1, false}).reset);
  CHECK(h.begin({16, 100, 50, 1, false}).reset);    // skipped a frame (was disabled)
  CHECK(h.begin({17, 200, 50, 1, false}).reset);    // resize
  CHECK(h.begin({18, 200, 50, 2, false}).reset);    // images re-created
  h.forceReset();
  CHECK(h.begin({19, 200, 50, 2, false}).reset);
  CHECK(!h.begin({20, 200, 50, 2, false}).reset);

  // Depth dilation: nearest (largest inverse depth) neighbour, centre kept unless clearly nearer.
  CHECK(dilatePick({0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f}) == 4);   // flat
  CHECK(dilatePick({0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.505f, 0.5f, 0.5f, 0.5f}) == 4); // below eps
  CHECK(dilatePick({0.2f, 0.2f, 0.9f, 0.2f, 0.2f, 0.8f, 0.2f, 0.2f, 0.2f}) == 2);   // foreground edge
  CHECK(dilatePick({0.9f, 0.9f, 0.9f, 0.9f, 0.95f, 0.9f, 0.9f, 0.9f, 0.9f}) == 4);  // centre nearest
  CHECK(dilatePick({0.7f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.7f}) == 0);   // tie: first
  CHECK(!depthDilateOn(1.0f, nullptr, false));
  CHECK(depthDilateOn(1.0f, nullptr, true) && !depthDilateOn(0.0f, nullptr, true));
  CHECK(!depthDilateOn(1.0f, "0", true) && depthDilateOn(0.0f, "1", true));
  CHECK(depthDilateOn(1.0f, "x", true));
  {
    ParamBlock t(Kind::Taa), s(Kind::Stabilize);
    CHECK(t.get("depth_dilate") == 1.0f && s.get("depth_dilate") == 1.0f);
  }

  if (g_fail) { std::printf("%d failures\n", g_fail); return 1; }
  std::printf("temporal logic: all tests passed\n");
  return 0;
}
