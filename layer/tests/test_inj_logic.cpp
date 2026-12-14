// SPDX-License-Identifier: MIT-0
// Unit tests for the injector's pure logic (depth pick, reversed-Z, fits, recorder JSON).
#include "inj_logic.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace refrakt::layer::inj;

static int g_fail = 0;
#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); \
      ++g_fail;                                                                  \
    }                                                                            \
  } while (0)

static DepthCandidate cand(uint64_t id, uint32_t w, uint32_t h, uint32_t draws, uint32_t samples = 1,
                           VkFormat f = VK_FORMAT_D32_SFLOAT) {
  DepthCandidate c;
  c.id = id;
  c.width = w;
  c.height = h;
  c.draws = draws;
  c.samples = samples;
  c.format = f;
  return c;
}

int main() {
  // formats / aspects
  CHECK(isDepthFormat(VK_FORMAT_D24_UNORM_S8_UINT));
  CHECK(isDepthFormat(VK_FORMAT_X8_D24_UNORM_PACK32));
  CHECK(!isDepthFormat(VK_FORMAT_R32_SFLOAT));
  CHECK(barrierAspect(VK_FORMAT_D24_UNORM_S8_UINT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL) ==
        VK_IMAGE_ASPECT_DEPTH_BIT);
  CHECK(barrierAspect(VK_FORMAT_D24_UNORM_S8_UINT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) ==
        (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));

  // pick: shadow map (square, more draws) loses to the scene depth
  {
    std::vector<DepthCandidate> c = {cand(1, 4096, 4096, 900), cand(2, 1920, 1080, 600), cand(3, 960, 540, 40)};
    CHECK(pickMainDepth(c, 1920, 1080) == 1);
  }
  // dynamic resolution: 67 % per axis still plausible
  {
    std::vector<DepthCandidate> c = {cand(1, 1280, 720, 300)};
    CHECK(pickMainDepth(c, 1920, 1080) == 0);
  }
  // MSAA scene depth wins; the 1-draw single-sample leftover is below the 10 % floor
  {
    std::vector<DepthCandidate> c = {cand(1, 1920, 1080, 500, 4), cand(2, 1920, 1080, 3, 1)};
    CHECK(pickMainDepth(c, 1920, 1080) == 0);
    c[0].layers = 6;  // cube/array: not the scene depth -> leftover is all that's left
    CHECK(pickMainDepth(c, 1920, 1080) == 1);
  }
  {
    std::vector<DepthCandidate> c = {cand(1, 64, 64, 10)};
    CHECK(pickMainDepth(c, 1920, 1080) == -1);
    CHECK(pickMainDepth({}, 1920, 1080) == -1);
  }
  // tie -> larger image
  {
    std::vector<DepthCandidate> c = {cand(1, 1600, 900, 100), cand(2, 1920, 1080, 100)};
    CHECK(pickMainDepth(c, 1920, 1080) == 1);
  }

  CHECK(copyAtPassEnd(50, 100));
  CHECK(!copyAtPassEnd(49, 100));
  CHECK(!copyAtPassEnd(0, 0));
  CHECK(copyAtPassEnd(1, 0));

  // reversed-Z: sky region at 0 -> reversed
  {
    std::vector<float> z(2304);
    for (size_t i = 0; i < z.size(); ++i) z[i] = i < 500 ? 0.0f : 0.001f + 0.3f * float(i) / float(z.size());
    ZStats s = analyseZ(z.data(), z.size());
    CHECK(!s.flat);
    CHECK(s.farVote == 1);
    ReversedZDetector d;
    d.add(s);
    CHECK(d.decided() && d.reversed());
  }
  // standard-Z indoor (no far region): median near 1 -> standard
  {
    std::vector<float> z(2304);
    for (size_t i = 0; i < z.size(); ++i) z[i] = 0.95f + 0.049f * float(i) / float(z.size());
    ZStats s = analyseZ(z.data(), z.size());
    CHECK(!s.flat && s.farVote == -1 && s.median > 0.9f);
    ReversedZDetector d;
    d.add(s);
    CHECK(d.decided() && !d.reversed());
    CHECK(disparityScale(z.data(), z.size(), false) > 15.0f);
  }
  // cleared buffer: flat, doesn't vote
  {
    std::vector<float> z(2304, 1.0f);
    ZStats s = analyseZ(z.data(), z.size());
    CHECK(s.flat);
    ReversedZDetector d;
    d.add(s);
    CHECK(!d.decided());
  }

  // affine fit
  {
    std::vector<float> x(500), y(500);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = 0.01f + float(i) / 600.0f;
      y[i] = 2.5f * x[i] + 0.1f;
    }
    x[0] = 0.0f;  // sky excluded
    y[0] = 99.0f;
    AffineFit f = fitAffine(x.data(), y.data(), x.size());
    CHECK(f.ok && std::fabs(f.a - 2.5) < 1e-3 && std::fabs(f.b - 0.1) < 1e-3 && f.r2 > 0.999 && f.n == 499);
    AffineFit g = fitAffine(x.data(), y.data(), 3);
    CHECK(!g.ok);
    // applying it: model -> engine 0..1 scale
    CalibMap cm = calibMap(f, 2.0f, 1.0);
    CHECK(cm.ok);
    const float xe = 0.3f, m = float(2.5 * xe + 0.1);
    CHECK(std::fabs(cm.k * m + cm.c - 2.0f * xe) < 1e-4f);
    CHECK(!calibMap(f, 2.0f, kCalibMaxAgeSec + 1).ok);
    AffineFit weak = f;
    weak.r2 = 0.2;
    CHECK(!calibMap(weak, 2.0f, 1.0).ok);
    CHECK(!calibMap(g, 2.0f, 1.0).ok);
  }

  // recorder JSON (what ml/refrakt_ml/ingest.py reads)
  {
    RecordMeta m;
    m.frame = 12;
    m.cw = 1920;
    m.ch = 1080;
    m.colorFormat = VK_FORMAT_B8G8R8A8_UNORM;
    m.dw = 1920;
    m.dh = 1080;
    m.draws = 345;
    m.reversedGuess = 1;
    std::string j = recordJson(m);
    CHECK(j.find("\"file\":\"f000012.color.raw\"") != std::string::npos);
    CHECK(j.find("\"file\":\"f000012.depth.raw\"") != std::string::npos);
    CHECK(j.find("\"format\":126") != std::string::npos);  // D32_SFLOAT
    CHECK(j.find("\"draws\":345") != std::string::npos);
    CHECK(j.find("\"layer_reversed_z\":true") != std::string::npos);
    CHECK(j.find("\"preui\"") == std::string::npos);
    CHECK(j.back() == '\n');
    m.preUiK = 2;
    j = recordJson(m);
    CHECK(j.find("\"preui\":{\"file\":\"f000012.preui.raw\"") != std::string::npos);
    CHECK(j.find("\"boundary\":2}") != std::string::npos);
  }
  CHECK(colorBytes(VK_FORMAT_A2B10G10R10_UNORM_PACK32) == 4);
  CHECK(colorBytes(VK_FORMAT_R16G16B16A16_SFLOAT) == 8);
  CHECK(colorBytes(VK_FORMAT_R8_UNORM) == 0);

  // recorder JSON with clip fields and MV / G-buffer targets
  {
    RecordMeta m;
    m.frame = 3;
    m.clip = 2;
    m.dropped = 7;
    RecTarget t;
    t.kind = "mv";
    t.index = 0;
    t.file = recordFileName(3, "mv0");
    t.w = 960;
    t.h = 540;
    t.format = VK_FORMAT_R16G16_SFLOAT;
    t.score = 9.5;
    t.reasons = "a,\"b\"";
    m.targets.push_back(t);
    t.kind = "gbuf";
    t.index = 2;
    t.file = recordFileName(3, "gbuf2");
    m.targets.push_back(t);
    const std::string j = recordJson(m);
    CHECK(j.find("\"clip\":2") != std::string::npos);
    CHECK(j.find("\"dropped\":7") != std::string::npos);
    CHECK(j.find("\"mv\":[{\"index\":0,\"file\":\"f000003.mv0.raw\"") != std::string::npos);
    CHECK(j.find("\"gbuffer\":[{\"index\":2,\"file\":\"f000003.gbuf2.raw\"") != std::string::npos);
    CHECK(j.find("a,\\\"b\\\"") != std::string::npos);
    CHECK(j.back() == '\n' && j[j.size() - 2] == '}');
    RecordMeta n;
    CHECK(recordJson(n).find("\"mv\"") == std::string::npos);
  }

  // motion-vector scoring
  {
    CHECK(mvFormatPrior(VK_FORMAT_R16G16_SFLOAT) > mvFormatPrior(VK_FORMAT_R8G8_UNORM));
    CHECK(mvFormatPrior(VK_FORMAT_R8G8B8A8_UNORM) < 0);
    CHECK(rawTexelBytes(VK_FORMAT_R16G16_SFLOAT) == 4);
    CHECK(rawTexelBytes(VK_FORMAT_R32G32_SFLOAT) == 8);
    auto mv = [](uint64_t id, uint32_t w, uint32_t h, VkFormat f) {
      MvCandidate c;
      c.id = id;
      c.width = w;
      c.height = h;
      c.format = f;
      return c;
    };
    // render res 1280x720 under a 1920x1080 swapchain
    MvCandidate taa = mv(1, 1280, 720, VK_FORMAT_R16G16_SFLOAT);
    taa.use.shaderWrites = 1;
    taa.use.reads = 1;
    taa.use.readsWithDepth = 1;
    MvCandidate plain = mv(2, 1280, 720, VK_FORMAT_R16G16_SFLOAT);
    plain.use.attachWrites = 1;
    MvCandidate wrongSize = mv(3, 640, 360, VK_FORMAT_R16G16_SFLOAT);
    wrongSize.use = taa.use;
    MvCandidate hdr = mv(4, 1280, 720, VK_FORMAT_R16G16B16A16_SFLOAT);
    hdr.use.attachWrites = 2;
    MvCandidate ueVel = mv(5, 1280, 720, VK_FORMAT_R16G16B16A16_UNORM);
    ueVel.use.attachWrites = 1;
    ueVel.use.attachWritesWithDepth = 1;
    MvCandidate rgba8 = mv(6, 1280, 720, VK_FORMAT_R8G8B8A8_UNORM);
    rgba8.use = taa.use;
    MvCandidate ms = taa;
    ms.samples = 4;
    const MvScore a = scoreMv(taa, 1280, 720, 1920, 1080), b = scoreMv(plain, 1280, 720, 1920, 1080);
    CHECK(a.ok && b.ok && a.score > b.score);
    CHECK(a.reasons.find("read-with-main-depth") != std::string::npos);
    CHECK(!scoreMv(wrongSize, 1280, 720, 1920, 1080).ok);
    CHECK(!scoreMv(hdr, 1280, 720, 1920, 1080).ok);  // 4-ch without the TAA/geometry signature
    CHECK(scoreMv(ueVel, 1280, 720, 1920, 1080).ok);
    CHECK(!scoreMv(rgba8, 1280, 720, 1920, 1080).ok);
    CHECK(!scoreMv(ms, 1280, 720, 1920, 1080).ok);
    // display-size MV is allowed (upscaler output-res MV), below a render-size one
    MvCandidate disp = mv(7, 1920, 1080, VK_FORMAT_R16G16_SFLOAT);
    disp.use = taa.use;
    const MvScore ds = scoreMv(disp, 1280, 720, 1920, 1080);
    CHECK(ds.ok && ds.score < a.score);
    // reused everywhere: penalised
    MvCandidate reused = plain;
    reused.use.attachWrites = 9;
    CHECK(scoreMv(reused, 1280, 720, 1920, 1080).score < b.score);

    MvTracker tr(2, 4.0);
    std::vector<MvCandidate> frame = {plain, taa, wrongSize, hdr};
    for (int i = 0; i < 10; ++i) tr.update(frame, 1280, 720, 1920, 1080);
    CHECK(tr.picks().size() == 2);
    CHECK(!tr.picks().empty() && tr.picks()[0].id == 1);
    // a slightly better newcomer does not instantly displace the current top-2 set
    MvCandidate other = plain;
    other.id = 8;
    other.use.reads = 1;
    frame.push_back(other);
    tr.update(frame, 1280, 720, 1920, 1080);
    CHECK(tr.picks().size() == 2 && tr.picks()[1].id == 2);
    // gone candidates decay out
    for (int i = 0; i < 30; ++i) tr.update({}, 1280, 720, 1920, 1080);
    CHECK(tr.picks().empty());
  }

  // clip gate: bursts only start with enough free slots, drops are counted
  {
    ClipGate g;
    g.burst = 2;
    CHECK(!g.decide(false, 4));
    CHECK(g.decide(true, 4));   // burst starts
    CHECK(g.decide(true, 3));   // second frame of the burst
    CHECK(!g.decide(true, 1));  // not enough for a new burst
    CHECK(g.dropped == 1);
    CHECK(g.decide(true, 2));
    CHECK(g.decide(false, 1));  // reserved frame of the burst still recorded
    CHECK(!g.decide(false, 4));
    CHECK(triggerOn("1", 1) && triggerOn("", 0) && !triggerOn("0", 1) && !triggerOn("", -1));
  }

  {  // depth source: engine wins, the model is a fallback only (never per-frame flips)
    CHECK(depthFallbackPick(true, true, true, 0) == DepthPick::Engine);
    CHECK(depthFallbackPick(true, false, false, 500) == DepthPick::Engine);  // AI depth off: engine still used
    CHECK(depthFallbackPick(false, true, true, 0) == DepthPick::Calibrated);
    CHECK(depthFallbackPick(false, false, true, kDepthRawFallbackPresents - 1) == DepthPick::None);
    CHECK(depthFallbackPick(false, false, true, kDepthRawFallbackPresents) == DepthPick::Model);
    CHECK(depthFallbackPick(false, false, false, 100000) == DepthPick::None);  // AI depth off: nothing
    CHECK(kDepthHoldPresents < kDepthRawFallbackPresents);
  }

  // rendered area: the draws' viewport, not the renderArea of a padded target
  {
    VkRect2D r = viewportRect(VkViewport{0.f, 810.f, 1440.f, -810.f, 0.f, 1.f});  // Y-flipped
    CHECK(r.offset.x == 0 && r.offset.y == 0 && r.extent.width == 1440 && r.extent.height == 810);
    r = viewportRect(VkViewport{0.5f, 0.5f, 1920.f, 1080.f, 0.f, 1.f});  // DXVK D3D9 half-pixel offset
    CHECK(r.offset.x == 0 && r.offset.y == 0 && r.extent.width == 1920 && r.extent.height == 1080);
    r = viewportRect(VkViewport{100.f, 40.5f, 1440.f, 810.f, 0.f, 1.f});
    CHECK(r.offset.x == 100 && r.offset.y == 40 && r.extent.width == 1440 && r.extent.height == 810);
    ViewVote v;
    VkRect2D b{};
    CHECK(!v.best(b));
    v.add({{0, 0}, {1440, 810}}, 500);
    v.add({{0, 0}, {256, 256}}, 20);  // a few small-viewport draws in the same pass
    v.add({{0, 0}, {1440, 810}}, 100);
    CHECK(v.best(b) && b.extent.height == 810 && v.n[0] == 600);
    const VkExtent2D img{1440, 812};
    const VkRect2D full{{0, 0}, img};
    VkRect2D a = resolveArea(full, true, b, img);
    CHECK(a.extent.width == 1440 && a.extent.height == 810);
    a = resolveArea(full, false, b, img);  // no viewport seen: renderArea
    CHECK(a.extent.height == 812);
    a = resolveArea(full, true, VkRect2D{{0, 0}, {1440, 900}}, img);  // outside the image
    CHECK(a.extent.height == 812);
    a = resolveArea(full, true, VkRect2D{{0, 0}, {300, 200}}, img);  // too small to be the view
    CHECK(a.extent.height == 812);
    a = resolveArea(VkRect2D{}, false, b, img);
    CHECK(a.extent.width == 1440 && a.extent.height == 812);
  }

  // OpenGL on Zink: FBO depth is bottom-up (positive viewport heights), the window-system
  // framebuffer upright (negative heights, Gallium Y_0_TOP); native Vulkan never flips in auto
  {
    CHECK(isZinkEngine("mesa zink"));
    CHECK(!isZinkEngine("DXVK") && !isZinkEngine(nullptr) && !isZinkEngine(""));
    CHECK(depthFlipY(-1, true, 7, 0));    // Minecraft: main pass in an FBO
    CHECK(!depthFlipY(-1, true, 0, 12));  // glxgears: window-system framebuffer
    CHECK(!depthFlipY(-1, true, 0, 0));   // no viewport seen
    CHECK(!depthFlipY(-1, false, 50, 0)); // native Vulkan game
    CHECK(depthFlipY(1, false, 0, 9));    // REFRAKT_INJ_FLIP_Y=1
    CHECK(!depthFlipY(0, true, 9, 0));    // REFRAKT_INJ_FLIP_Y=0
    VkViewport vp{0, 720, 1280, -720, 0, 1};  // a flipped viewport covers the same pixels
    VkRect2D r = viewportRect(vp);
    CHECK(r.offset.y == 0 && r.extent.height == 720);
  }

  // pre-UI grab: formats, draw classes, tracker, alpha lower bound
  {
    CHECK(preUiCompatible(VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_B8G8R8A8_UNORM));
    CHECK(preUiCompatible(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UNORM_PACK32));
    CHECK(!preUiCompatible(VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM));  // channel swap
    CHECK(!preUiCompatible(VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_B8G8R8A8_UNORM));
    // 10-bit backbuffer (vkd3d / UE5) with an 8-bit swapchain: compatible through a converting blit
    CHECK(preUiCompatible(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_B8G8R8A8_UNORM));
    CHECK(preUiNeedsBlit(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_B8G8R8A8_SRGB));
    CHECK(!preUiNeedsBlit(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UNORM_PACK32));
    CHECK(!preUiNeedsBlit(VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM));
    CHECK(classifyPreDraw(true, true, 1, true, true) == PreDraw::Scene);
    CHECK(classifyPreDraw(true, true, -1, true, false) == PreDraw::Scene);  // unknown state: on
    CHECK(classifyPreDraw(true, true, 0, true, true) == PreDraw::Candidate);  // HUD with depth bound, test off
    CHECK(classifyPreDraw(true, false, 1, true, true) == PreDraw::Candidate);  // other depth (2D pass)
    CHECK(classifyPreDraw(true, false, 1, false, false) == PreDraw::Other);
    CHECK(classifyPreDraw(false, true, 1, true, true) == PreDraw::Other);

    PreUiTracker t;
    CHECK(t.target() == 0 && !t.use());
    for (int i = 0; i < 3; ++i) t.feed(0, 0.08);  // HUD share 8 %
    CHECK(t.locked() && t.use() && t.target() == 0);
    t.feed(0, 0.95);  // one menu frame: not used, still locked
    CHECK(t.locked() && !t.use());
    t.feed(0, 0.05);
    CHECK(t.use());
    // boundary 0 is before a full-screen post pass: search moves on
    PreUiTracker u;
    for (int i = 0; i < 3; ++i) u.feed(0, 0.99);
    CHECK(u.target() == 1 && !u.locked());
    u.feed(0, 0.01);  // late result of the old boundary: ignored
    CHECK(!u.locked() && u.good() == 0);
    for (int i = 0; i < 3; ++i) u.feed(1, 0.04);
    CHECK(u.locked() && u.target() == 1);
    // nothing found up to kMaxK: cooldown (no snapshots), then retry from 0
    PreUiTracker w;
    for (int k = 0; k <= PreUiTracker::kMaxK; ++k)
      for (int i = 0; i < 3; ++i) w.feed(k, 1.0);
    CHECK(w.target() == -1 && w.searches() == 1);
    for (int i = 0; i < PreUiTracker::kCooldown; ++i) w.miss();
    CHECK(w.target() == 0);
    // locked, then no snapshots for a long time (menu without 3D): unlocks
    for (int i = 0; i < 3; ++i) w.feed(0, 0.04);
    CHECK(w.locked());
    for (int i = 0; i < PreUiTracker::kMissToUnlock; ++i) w.miss();
    CHECK(!w.locked());
    // engine profile limit: a 15 % HUD (TF2 with panel shadows) locks, a menu (97 %) does not
    PreUiTracker p;
    for (int i = 0; i < 3; ++i) p.feed(0, 0.15);
    CHECK(!p.locked());
    PreUiTracker q;
    q.setGoodMax(PreUiTracker::kGoodMaxProfile);
    for (int i = 0; i < 3; ++i) q.feed(0, 0.15);
    CHECK(q.locked() && q.use());
    PreUiTracker r;
    r.setGoodMax(PreUiTracker::kGoodMaxProfile);
    for (int i = 0; i < 3; ++i) r.feed(0, 0.97);
    CHECK(!r.locked() && r.target() == 1);
    // profile max k 1 (UE): a popup walks k 0 -> 1 -> cooldown, then back to 0 / 1, never 2
    PreUiTracker u2;
    u2.setMaxK(1);
    for (int k = 0; k <= 1; ++k)
      for (int i = 0; i < 3; ++i) u2.feed(k, 0.75);
    CHECK(u2.target() == -1);
    for (int i = 0; i < PreUiTracker::kCooldown; ++i) u2.miss();
    CHECK(u2.target() == 0);
    PreUiTracker u3;  // UE: exactly k 1
    u3.setMaxK(1);
    u3.setMinK(1);
    CHECK(u3.target() == 1);
    for (int i = 0; i < 3; ++i) u3.feed(1, 0.8);
    CHECK(u3.target() == -1);
    for (int i = 0; i < PreUiTracker::kCooldown; ++i) u3.miss();
    CHECK(u3.target() == 1);
    for (int i = 0; i < 3; ++i) u3.feed(1, 0.05);
    CHECK(u3.locked() && u3.target() == 1);

    const float s[3] = {0.3f, 0.3f, 0.3f};
    const float same[3] = {0.301f, 0.3f, 0.299f};
    const float white[3] = {1.0f, 1.0f, 1.0f};
    const float panel[3] = {0.183f, 0.183f, 0.183f};  // 45 % dark panel (H 0.04) over 0.3
    CHECK(preUiAlphaMin(same, s) == 0.0f);
    CHECK(std::fabs(preUiAlphaMin(white, s) - 1.0f) < 1e-6f);
    const float ap = preUiAlphaMin(panel, s);
    CHECK(ap > 0.35f && ap <= 0.45f);  // lower bound of the true 0.45
  }

  if (g_fail) std::fprintf(stderr, "%d failure(s)\n", g_fail);
  return g_fail ? 1 : 0;
}
