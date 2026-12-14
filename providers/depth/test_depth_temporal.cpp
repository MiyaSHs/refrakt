// SPDX-License-Identifier: MIT-0
// Unit test for the depth provider's temporal smoothing logic (CPU mirror).
#include <cmath>
#include <cstdio>

#include "depth_rate_logic.h"
#include "depth_temporal_logic.h"

using namespace refrakt::depth;

static int g_fail = 0;
#define CHECK(c)                                                             \
  do {                                                                       \
    if (!(c)) {                                                              \
      fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #c); \
      ++g_fail;                                                              \
    }                                                                        \
  } while (0)

static void testSceneScale() {
  SceneScale sc;
  sc.update(0.f, false);  // far content
  CHECK(sc.invRatio == 0.f);
  sc.update(10.f, false);
  CHECK(sc.invRatio > 0.f && sc.invRatio < 0.1f);  // smoothed toward 0.1
  sc.update(10.f, true);                            // cut: snap
  CHECK(std::fabs(sc.invRatio - 0.1f) < 1e-6f);
  sc.update(0.5f, false);  // nonsense ratio < 1 = unknown -> toward 0
  CHECK(sc.invRatio < 0.1f);
}

// [depth] rate_hz: schedule + early refresh triggers.
static void testRate() {
  CHECK(parseRateSettings(std::nullopt, nullptr).hz == 60.f);
  CHECK(!parseRateSettings(std::string("0"), nullptr).enabled());
  CHECK(!parseRateSettings(std::string("off"), nullptr).enabled());
  CHECK(parseRateSettings(std::string("30"), "120").hz == 120.f);  // env wins
  CHECK(!parseRateSettings(std::string("30"), "every").enabled());
  CHECK(parseRateSettings(std::nullopt, nullptr, std::string("0.1")).holes == 0.1f);
  RateSettings s;  // 60 Hz
  WarpStats none;
  RateController c;
  // off / no warp possible: every frame
  CHECK(c.decide(0.0, 0.004, false, none, RateSettings{0.f}, true, false) == Refresh::Every);
  CHECK(c.decide(0.0, 0.004, false, none, s, false, false) == Refresh::Every);
  // 240 fps at 60 Hz: one request every 4 frames on average
  int n = 0;
  for (int f = 0; f < 240; ++f) {
    const double t = f / 240.0;
    Refresh r = c.decide(t, 1 / 240.0, false, none, s, true, false);
    if (r != Refresh::None) {
      CHECK(r == Refresh::Due);
      c.submitted(t, r, s);
      ++n;
    }
  }
  CHECK(n >= 59 && n <= 61);
  // 144 fps at 60 Hz: still ~60/s (half-frame slack keeps the phase)
  c.reset();
  n = 0;
  for (int f = 0; f < 144; ++f) {
    const double t = f / 144.0;
    Refresh r = c.decide(t, 1 / 144.0, false, none, s, true, false);
    if (r != Refresh::None) c.submitted(t, r, s), ++n;
  }
  CHECK(n >= 57 && n <= 63);
  // early triggers between due times
  c.reset();
  c.submitted(0.0, Refresh::Due, s);
  WarpStats st;
  st.valid = true;
  CHECK(c.decide(0.004, 0.004, false, st, s, true, false) == Refresh::None);
  CHECK(c.decide(0.004, 0.004, true, st, s, true, false) == Refresh::Cut);
  st.holeFrac = 0.2f;
  CHECK(c.decide(0.004, 0.004, false, st, s, true, false) == Refresh::Holes);
  CHECK(c.decide(0.004, 0.004, false, st, s, true, true) == Refresh::None);  // one already in flight
  st.holeFrac = 0.f;
  st.meanConf = 0.1f;
  CHECK(c.decide(0.004, 0.004, false, st, s, true, false) == Refresh::Conf);
  st.meanConf = 1.f;
  st.meanMv = 0.05f;
  CHECK(c.decide(0.004, 0.004, false, st, s, true, false) == Refresh::Fast);
  st.valid = false;  // stale / missing stats never trigger
  CHECK(c.decide(0.004, 0.004, false, st, s, true, false) == Refresh::None);
  // an early refresh restarts the schedule
  c.submitted(0.004, Refresh::Holes, s);
  CHECK(c.decide(0.010, 0.004, false, none, s, true, false) == Refresh::None);
  CHECK(c.decide(0.020, 0.004, false, none, s, true, false) == Refresh::Due);
}

int main() {
  auto off = parseTemporalSettings(std::nullopt, std::nullopt, nullptr);
  CHECK(!off.enabled());
  auto on = parseTemporalSettings(std::string("0.7"), std::string("0.2"), nullptr);
  CHECK(on.enabled() && std::fabs(on.histWeight - 0.7f) < 1e-6f && std::fabs(on.reject - 0.2f) < 1e-6f);
  CHECK(parseTemporalSettings(std::string("5"), std::nullopt, nullptr).histWeight == 0.95f);
  CHECK(parseTemporalSettings(std::string("true"), std::nullopt, nullptr).enabled());
  CHECK(parseTemporalSettings(std::string("0.5"), std::nullopt, "0").histWeight == 0.f);  // env wins
  CHECK(parseTemporalSettings(std::string("junk"), std::nullopt, nullptr).histWeight == 0.f);

  TemporalSettings s{0.8f, 0.1f};
  // agreeing history: EMA
  CHECK(std::fabs(temporalBlend(0.5f, 0.52f, true, 1.f, s) - (0.5f + 0.02f * 0.8f)) < 1e-6f);
  // disagreeing history (disocclusion): dropped
  CHECK(temporalBlend(0.5f, 0.9f, true, 1.f, s) == 0.5f);
  // reprojected outside the frame or zero confidence: current only
  CHECK(temporalBlend(0.5f, 0.52f, false, 1.f, s) == 0.5f);
  CHECK(temporalBlend(0.5f, 0.52f, true, 0.f, s) == 0.5f);
  // soft band between reject/2 and reject
  float mid = temporalBlend(0.5f, 0.575f, true, 1.f, s);
  CHECK(mid > 0.5f && mid < 0.5f + 0.075f * 0.8f);

  // ---- [depth] temporal ----
  CHECK(parseTemporalFilterSettings(std::nullopt, nullptr).strength == 0.85f);  // on by default
  CHECK(!parseTemporalFilterSettings(std::string("off"), nullptr).enabled());
  CHECK(parseTemporalFilterSettings(std::string("0.5"), nullptr).strength == 0.5f);
  CHECK(!parseTemporalFilterSettings(std::string("0.5"), "0").enabled());  // env wins
  CHECK(parseTemporalFilterSettings(std::string("3"), nullptr).strength == 0.95f);
  TemporalFilterSettings fs;
  // A prediction that drifted in scale and shift (hist = 0.8 * cur + 0.1) is pulled back,
  // damped towards identity.
  {
    AlignSums m;
    for (int i = 0; i < 1000; ++i) {
      float cur = float(i) / 1000.f;
      m.add(1.f, cur, 0.8f * cur + 0.1f);
    }
    Alignment al = solveAlignment(m, fs);
    CHECK(!al.cut);
    CHECK(std::fabs(al.a - (0.8f + 0.2f * fs.damp)) < 1e-3f);
    CHECK(std::fabs(al.b - 0.1f * (1.f - fs.damp)) < 1e-3f);
    // flat region only: shift-only fit
    AlignSums f;
    for (int i = 0; i < 100; ++i) f.add(1.f, 0.5f, 0.55f);
    Alignment af = solveAlignment(f, fs);
    CHECK(!af.cut && af.a == 1.f && std::fabs(af.b - 0.05f * (1.f - fs.damp)) < 1e-4f);
  }
  // Scene cut: almost no stable pixels -> identity + cut, and a reset always cuts.
  {
    AlignSums m;
    for (int i = 0; i < 1000; ++i) m.add(i < 20 ? 1.f : 0.f, 0.5f, 0.5f);
    CHECK(solveAlignment(m, fs).cut);
    AlignSums ok;
    for (int i = 0; i < 100; ++i) ok.add(1.f, 0.5f, 0.5f);
    CHECK(solveAlignment(ok, fs, true).cut);
  }
  // Outliers (a moving object) barely move the fit: the Cauchy weight from the previous fit.
  {
    Alignment prev{1.f, 0.f, false};
    CHECK(alignWeight(0.5f, 0.5f, 4.f, 1.f, true, prev, fs) == 1.f);
    CHECK(alignWeight(0.5f, 0.9f, 4.f, 1.f, true, prev, fs) < 0.02f);
    CHECK(alignWeight(0.5f, 0.5f, 0.f, 1.f, true, prev, fs) == 0.f);   // no history
    CHECK(alignWeight(0.5f, 0.5f, 4.f, 1.f, false, prev, fs) == 0.f);  // on a depth edge
  }
  // Blend: history accumulates up to `strength`; disocclusion (colour or depth) resets.
  {
    Alignment id{1.f, 0.f, false};
    BlendOut b1 = temporalBlendPixel(0.50f, 0.52f, 1.f, 1.f, id, fs);
    CHECK(std::fabs(b1.depth - 0.51f) < 1e-5f && b1.count == 2.f);  // n = 1 -> w = 0.5
    BlendOut b2 = temporalBlendPixel(0.50f, 0.52f, 15.f, 1.f, id, fs);
    CHECK(std::fabs(b2.depth - (0.50f + 0.02f * fs.strength)) < 1e-5f && b2.count == fs.maxCount);
    BlendOut occ = temporalBlendPixel(0.50f, 0.80f, 15.f, 1.f, id, fs);
    CHECK(occ.depth == 0.50f && occ.count == 1.f);
    BlendOut col = temporalBlendPixel(0.50f, 0.52f, 15.f, colorAgree(0.2f, fs), id, fs);
    CHECK(col.depth == 0.50f && col.count == 1.f);
    Alignment cut;
    CHECK(temporalBlendPixel(0.4f, 0.6f, 8.f, 1.f, cut, fs).depth == 0.4f);
    // alignment is applied before blending
    Alignment al{0.8f, 0.1f, false};
    CHECK(std::fabs(temporalBlendPixel(0.5f, 0.5f, 0.f, 1.f, al, fs).depth - 0.5f) < 1e-6f);
  }
  // ---- [depth] refine ----
  CHECK(parseRefineSettings(std::nullopt, nullptr).strength == 1.f);  // on by default
  CHECK(!parseRefineSettings(std::string("off"), nullptr).enabled());
  CHECK(parseRefineSettings(std::string("0.4"), nullptr).strength == 0.4f);
  CHECK(parseRefineSettings(std::string("7"), nullptr).strength == 1.f);
  CHECK(!parseRefineSettings(std::string("on"), "0").enabled());  // env wins
  // ---- [depth] edge_radius ----
  CHECK(parseEdgeRadius(std::nullopt, nullptr) == kEdgeRadiusAuto);
  CHECK(parseEdgeRadius(std::string("auto"), nullptr) == kEdgeRadiusAuto);
  CHECK(parseEdgeRadius(std::string("off"), nullptr) == 0);
  CHECK(parseEdgeRadius(std::string("2"), nullptr) == 2);
  CHECK(parseEdgeRadius(std::string("99"), nullptr) == kEdgeRadiusMax);
  CHECK(parseEdgeRadius(std::string("2"), "0") == 0);  // env wins
  if (g_fail) fprintf(stderr, "%d failures\n", g_fail);
  else printf("test_depth_temporal: ok\n");
  testSceneScale();
  testRate();
  return g_fail ? 1 : 0;
}
