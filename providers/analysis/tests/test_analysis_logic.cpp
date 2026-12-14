// SPDX-License-Identifier: MIT-0
// Unit tests for the pure logic mirrored by the analysis compute shaders.
#include <cstdio>
#include <cstdlib>

#include "hud_logic.h"
#include "pyramid_logic.h"
#include "scene_cut_logic.h"

using namespace refrakt::analysis;

static int g_fail = 0;
#define CHECK(c)                                                         \
  do {                                                                   \
    if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
  } while (0)

static std::array<uint32_t, kHistBins> histOf(float centre, float spread, uint32_t n, uint32_t seed) {
  std::array<uint32_t, kHistBins> h{};
  uint32_t s = seed;
  for (uint32_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    const float r = (static_cast<float>(s >> 8) / 16777216.0f - 0.5f) * 2.0f * spread;
    h[lumaBin(centre + r)]++;
  }
  return h;
}

static void testPyramid() {
  const Extent2 k4{3840, 2160};
  CHECK(pyramidLevelExtent(k4, 0).w == 1920 && pyramidLevelExtent(k4, 0).h == 1080);
  CHECK(pyramidLevelExtent(k4, 2).w == 480 && pyramidLevelExtent(k4, 2).h == 270);
  CHECK(pyramidLevelCount(k4) == 11);  // 1920 -> 1
  const uint32_t n = pyramidLevelCount(k4);
  CHECK(pyramidLevelExtent(k4, n - 1).w == 1 && pyramidLevelExtent(k4, n - 1).h == 1);
  CHECK(pyramidLevelForWidth(k4, 480) == 2);
  const Extent2 odd{1, 1};
  CHECK(pyramidLevelCount(odd) == 1 && pyramidLevelExtent(odd, 0).w == 1);
  const Extent2 o2{1279, 719};
  CHECK(pyramidLevelExtent(o2, 0).w == 640 && pyramidLevelExtent(o2, 0).h == 360);
  CHECK(groups(1920, 8) == 240 && groups(1921, 8) == 241);
}

static void testSceneCut() {
  SceneCutState st;
  int cuts = 0;
  // Stable noisy scene with slow brightness drift: no cuts.
  for (int f = 0; f < 120; ++f) cuts += sceneCutStep(st, histOf(0.3f + f * 0.001f, 0.1f, 20000, f + 1));
  CHECK(cuts == 0);
  // Hard cut to a bright scene: exactly one cut.
  cuts = 0;
  int cutFrame = -1;
  for (int f = 0; f < 60; ++f) {
    if (sceneCutStep(st, histOf(0.8f, 0.1f, 20000, 1000 + f))) { ++cuts; if (cutFrame < 0) cutFrame = f; }
  }
  CHECK(cuts == 1 && cutFrame == 0);
  // Two cuts within minGap: second suppressed; after the gap allowed again.
  SceneCutState s2;
  for (int f = 0; f < 30; ++f) sceneCutStep(s2, histOf(0.2f, 0.05f, 20000, f + 7));
  CHECK(sceneCutStep(s2, histOf(0.8f, 0.05f, 20000, 99)));
  CHECK(!sceneCutStep(s2, histOf(0.2f, 0.05f, 20000, 100)));  // flash back within gap
  for (int f = 0; f < 20; ++f) sceneCutStep(s2, histOf(0.2f, 0.05f, 20000, 200 + f));
  CHECK(sceneCutStep(s2, histOf(0.85f, 0.05f, 20000, 300)));
  // First frame never a cut, distance in [0,1].
  SceneCutState s3;
  CHECK(!sceneCutStep(s3, histOf(0.9f, 0.01f, 100, 1)));
  sceneCutStep(s3, histOf(0.1f, 0.01f, 100, 2));
  CHECK(s3.lastDist <= 1.0f && s3.lastDist > 0.9f);
}

static void testHud() {
  HudParams p;
  // Static edgy pixel while the frame moves: turns on within ~N frames, stays on.
  HudPixel hud;
  hudPixelStep(p, hud, 0.9f, 0.5f, 0.5f, true);
  int onAt = -1;
  for (int f = 0; f < 120; ++f) {
    hudPixelStep(p, hud, 0.9f, 0.5f, 0.5f, false);
    if (hud.on > 0.5f && onAt < 0) onAt = f;
  }
  CHECK(onAt > 10 && onAt < 40);
  CHECK(hud.on > 0.5f);
  // A single changed frame (animated digit) must not drop it (hysteresis).
  hudPixelStep(p, hud, 0.5f, 0.5f, 0.5f, false);
  CHECK(hud.on > 0.5f);
  // Persistent change kills it.
  for (int f = 0; f < 6; ++f) hudPixelStep(p, hud, (f & 1) ? 0.2f : 0.8f, 0.5f, 0.5f, false);
  CHECK(hud.on < 0.5f);

  // Whole frame static (pause menu): no accumulation.
  HudPixel paused;
  hudPixelStep(p, paused, 0.9f, 0.5f, 0.0f, true);
  for (int f = 0; f < 200; ++f) hudPixelStep(p, paused, 0.9f, 0.5f, 0.0f, false);
  CHECK(paused.on < 0.5f && paused.conf < 1e-6f);

  // Flat static pixel (sky, letterbox) never turns on by itself.
  HudPixel flat;
  hudPixelStep(p, flat, 0.4f, 0.0f, 0.5f, true);
  for (int f = 0; f < 1000; ++f) hudPixelStep(p, flat, 0.4f, 0.0f, 0.5f, false);
  CHECK(flat.on < 0.5f && flat.conf <= p.flatCap + 1e-6f);

  // Moving scene pixel never turns on.
  HudPixel scene;
  hudPixelStep(p, scene, 0.1f, 0.3f, 0.5f, true);
  for (int f = 0; f < 200; ++f) hudPixelStep(p, scene, 0.1f + 0.1f * (f % 5), 0.3f, 0.5f, false);
  CHECK(scene.on < 0.5f);
  CHECK(p.flatCap < p.onT && p.offT < p.onT);

  // Rim: core is exactly 1, far from the core exactly 0 (no dilation ring).
  CHECK(hudRimStep(p, true, true, 0.0f, 0.0f, 0.0f).mask == 1.0f);
  CHECK(hudRimStep(p, false, false, 0.0f, 1.0f, 0.9f).mask == 0.0f);
  // Half-covered edge pixel (changes half as much as the scene) converges to ~0.5.
  HudRim r;
  for (int f = 0; f < 100; ++f) r = hudRimStep(p, false, true, 0.05f, 0.10f, r.alpha);
  CHECK(std::fabs(r.alpha - 0.5f) < 0.02f);
  CHECK(r.mask > 0.4f && r.mask < 0.6f);
  // Scene pixel next to the HUD that changes like its neighbours: stays 0.
  HudRim sc;
  for (int f = 0; f < 100; ++f) sc = hudRimStep(p, false, true, 0.10f, 0.11f, sc.alpha);
  CHECK(sc.mask == 0.0f);
  // Still view (no scene change nearby): the estimate is held, not reset.
  HudRim held = hudRimStep(p, false, true, 0.0f, 0.0f, 0.7f);
  CHECK(held.alpha == 0.7f);
  // Change EMA only moves while the frame moves.
  CHECK(hudChgStep(p, 0.2f, 0.0f, 0.0f) == 0.2f);
  CHECK(hudChgStep(p, 0.0f, 0.5f, 1.0f) > 0.0f);
  // Glyph interior: flat static pixel between two core edges fills; one-sided
  // (sky next to text) or moving pixels do not; flat static cap reaches fillConf.
  CHECK(hudEnclosed(p, p.flatCap, true, true, false, false));
  CHECK(!hudEnclosed(p, p.flatCap, true, false, true, false));
  CHECK(!hudEnclosed(p, 0.1f, true, true, true, true));
  CHECK(p.fillConf <= p.flatCap);
}

int main() {
  testPyramid();
  testSceneCut();
  testHud();
  if (g_fail) { std::printf("%d failures\n", g_fail); return EXIT_FAILURE; }
  std::printf("analysis logic: all tests passed\n");
  return EXIT_SUCCESS;
}
