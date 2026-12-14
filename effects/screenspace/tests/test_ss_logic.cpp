// SPDX-License-Identifier: MIT-0
// Unit tests for effects/screenspace/src/ss_logic.h, ssgi_logic.h, ssr_logic.h (pure logic).
#include "ss_logic.h"
#include "ssgi_logic.h"
#include "ssr_logic.h"

#include <cmath>
#include <random>

#include <cstdio>
#include <cstdlib>

using namespace refrakt::ss;

static int failures = 0;
#define CHECK(c)                                                    \
    do {                                                            \
        if (!(c)) {                                                 \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++failures;                                             \
        }                                                           \
    } while (0)

static void testResolution()
{
    CHECK(!useHalfRes(0, {1920, 1080}, 1.f));
    CHECK(useHalfRes(1, {1920, 1080}, 1.f));
    CHECK(!useHalfRes(2, {2560, 1440}, 1.f));
    CHECK(useHalfRes(2, {3840, 2160}, 1.f));
    CHECK(useHalfRes(0, {1920, 1080}, 0.75f));  // governor
    CHECK((workExtent({1921, 1081}, true) == Extent{961, 541}));
    CHECK((workExtent({1920, 1080}, false) == Extent{1920, 1080}));
}

static void testDepthSmooth()
{
    // auto: AI depth ~2/3 model texel, engine light; px scale with the output height
    CHECK(std::fabs(depthSmoothPx(-1.f, false, 1080) - kGtaoSmoothAi) < 1e-6f);
    CHECK(std::fabs(depthSmoothPx(-1.f, true, 1080) - kGtaoSmoothEngine) < 1e-6f);
    CHECK(std::fabs(depthSmoothPx(-1.f, false, 2160) - 2.f * kGtaoSmoothAi) < 1e-6f);
    CHECK(depthSmoothPx(0.f, false, 2160) == 0.f);  // 0 = off
    CHECK(std::fabs(depthSmoothPx(3.f, true, 1080) - 3.f) < 1e-6f);
    CHECK((kFlagSmooth & (kFlagReset | kFlagMotion | kFlagConf | kFlagHud | kFlagHdr | kFlagHalf)) == 0u);
    CHECK((kFlagSmooth & (ssgi::kFlagGi | ssgi::kFlagEngine | ssgi::kFlagTemporal | ssgi::kFlagNormalChk |
                          ssgi::kFlagDepthConf | ssgi::kFlagGuard)) == 0u);
}

static void testAtlas()
{
    const Extent e{1920, 1080};
    CHECK((mipSize(e, 0) == e));
    CHECK((mipSize(e, 1) == Extent{960, 540}));
    CHECK((mipSize(e, 4) == Extent{120, 68}));
    CHECK((mipOrigin(e, 1) == Extent{1920, 0}));
    CHECK((mipOrigin(e, 2) == Extent{1920, 540}));
    CHECK((mipOrigin(e, 3) == Extent{1920, 810}));
    CHECK((mipOrigin(e, 4) == Extent{1920, 945}));
    const Extent a = atlasExtent(e);
    CHECK(a.w == 2880 && a.h == 1080);
    // every MIP fits inside the atlas, for odd sizes too
    for (Extent s : {Extent{1, 1}, Extent{7, 3}, Extent{961, 541}, Extent{3840, 2160}}) {
        const Extent at = atlasExtent(s);
        for (int k = 0; k < kDepthMips; ++k) {
            const Extent o = mipOrigin(s, k), m = mipSize(s, k);
            CHECK(o.w + m.w <= at.w);
            CHECK(o.h + m.h <= at.h);
        }
    }
}

static void testQuality()
{
    CHECK(gtaoQuality(0).slices == 1 && gtaoQuality(0).steps == 2);
    CHECK(gtaoQuality(2).slices == 3 && gtaoQuality(2).steps == 3);
    CHECK(gtaoQuality(9).slices == 9);
    CHECK(gtaoQualityLevel(4, Extent{1920, 1080}) == 2);
    CHECK(gtaoQualityLevel(4, Extent{2560, 1440}) == 2);
    CHECK(gtaoQualityLevel(4, Extent{3840, 2160}) == 1);
    CHECK(gtaoQualityLevel(3, Extent{3840, 2160}) == 3);
    CHECK(gtaoQualityLevel(7, Extent{1920, 1080}) == 3);
}

static void testHistory()
{
    HistoryTracker h;
    const Extent e{100, 50};
    CHECK(h.begin({10, e, 1, false, true}));   // first frame
    const int w0 = h.writeIdx();
    CHECK(!h.begin({11, e, 1, false, true}));  // continuous
    CHECK(h.readIdx() == w0 && h.writeIdx() != w0);
    CHECK(h.begin({12, e, 1, true, true}));    // scene cut
    CHECK(h.begin({14, e, 1, false, true}));   // gap
    CHECK(h.begin({15, {200, 50}, 1, false, true}));  // resize
    CHECK(h.begin({16, {200, 50}, 2, false, true}));  // images recreated
    CHECK(!h.begin({17, {200, 50}, 2, false, true}));
    CHECK(h.begin({18, {200, 50}, 2, false, false}));  // disabled
    CHECK(h.begin({19, {200, 50}, 2, false, true}));   // re-enabled: stale
    h.forceReset();
    CHECK(h.begin({20, {200, 50}, 2, false, true}));
}

// ---- refrakt_ssgi (ssgi_logic.h) ----
static void testSsgiTables()
{
    namespace g = refrakt::ss::ssgi;
    CHECK(!g::useHalfRes(2, {1920, 1080}, 1.f));
    CHECK(g::useHalfRes(2, {2560, 1440}, 1.f));  // auto: half above 1080p
    CHECK(g::useHalfRes(2, {3840, 2160}, 1.f));
    CHECK(g::useHalfRes(0, {1920, 1080}, 0.5f));  // governor
    CHECK(!g::useHalfRes(0, {3840, 2160}, 1.f));
    CHECK(g::qualityLevel(4, {1920, 1080}) == 2);
    CHECK(g::qualityLevel(4, {2560, 1440}) == 2);
    CHECK(g::qualityLevel(4, {3840, 2160}) == 1);
    CHECK(g::qualityLevel(7, {3840, 2160}) == 3);
    // GI: auto resolution goes half from 1080p, full-res auto quality drops to medium
    CHECK(g::useHalfRes(2, {1920, 1080}, 1.f, true));
    CHECK(!g::useHalfRes(2, {1280, 720}, 1.f, true));
    CHECK(!g::useHalfRes(0, {1920, 1080}, 1.f, true));
    CHECK(g::qualityLevel(4, {1920, 1080}, true, false) == 1);
    CHECK(g::qualityLevel(4, {1920, 1080}, true, true) == 2);
    CHECK(g::qualityLevel(4, {1920, 1080}, false, false) == 2);
    CHECK(g::qualityLevel(3, {1920, 1080}, true, false) == 3);
    // ratio state: only [2, 256] is trusted
    CHECK(g::ratioStateValid(40.f) && g::ratioStateValid(2.f) && g::ratioStateValid(256.f));
    CHECK(!g::ratioStateValid(1.f) && !g::ratioStateValid(30000.f) && !g::ratioStateValid(INFINITY) &&
          !g::ratioStateValid(NAN));
    const auto m = g::quality(1, true), s = g::quality(1, false);
    CHECK(m.slices == 1 && m.steps == 6 && !m.normalCheck);
    CHECK(s.slices == 2 && s.steps == 2);
    CHECK(g::quality(2, true).slices == 2 && g::quality(2, true).normalCheck);
    CHECK(g::quality(3, false).slices == 4 && g::quality(3, false).steps == 4);
    CHECK(g::quality(0, true).steps == 4 && g::quality(0, false).slices == 1);
    // depth ratio: auto from depth.2 G (halved, clamped), fallback 40, user wins
    CHECK(g::autoRatio(0.f) == 40.f);
    CHECK(std::fabs(g::autoRatio(1.f / 40.f) - 20.f) < 1e-3f);
    CHECK(g::autoRatio(1.f) == 8.f);
    CHECK(g::autoRatio(1e-4f) == 60.f);
    CHECK(g::depthRatio(25.f, 0.1f) == 25.f);
    CHECK(g::depthRatio(0.f, 0.f) == 40.f);
    CHECK(g::smoothRatio(0.f, 20.f, false) == 20.f);  // invalid state
    CHECK(g::smoothRatio(40.f, 20.f, true) == 20.f);  // cut
    CHECK(std::fabs(g::smoothRatio(40.f, 20.f, false) - 38.f) < 1e-4f);
    // history caps / accumulation
    const auto cm = g::historyCaps(8, 24, true), cn = g::historyCaps(8, 24, false);
    CHECK(cm.ao == 8.f && cm.gi == 24.f && cn.ao == 4.f && cn.gi == 6.f);
    auto a = g::accumulate(0.f, 1.f, cm);
    CHECK(a.n == 1.f && a.alphaAo == 1.f && a.alphaGi == 1.f);
    float n = 0.f;
    for (int i = 0; i < 100; ++i) n = g::accumulate(n, 1.f, cm).n;
    a = g::accumulate(n, 1.f, cm);
    CHECK(a.n == 24.f && std::fabs(a.alphaAo - 1.f / 8.f) < 1e-6f && std::fabs(a.alphaGi - 1.f / 24.f) < 1e-6f);
    CHECK(g::accumulate(20.f, 0.f, cm).n == 1.f);  // rejected
    CHECK(g::atrousStep(0, 10.f) == 1 && g::atrousStep(1, 10.f) == 2 && g::atrousStep(1, 2.f) == 4);
    // history resets still come from HistoryTracker (shared with GTAO): see testHistory
}

static void testSsgiBitmask()
{
    namespace g = refrakt::ss::ssgi;
    CHECK(g::rangeMask(0, 32) == 0xffffffffu);
    CHECK(g::rangeMask(0, 0) == 0u);
    CHECK(g::rangeMask(5, 5) == 0u);
    CHECK(g::rangeMask(7, 3) == 0u);
    CHECK(g::rangeMask(0, 1) == 1u);
    CHECK(g::rangeMask(31, 32) == 0x80000000u);
    CHECK(g::popcount(g::rangeMask(4, 20)) == 16);
    for (float n : {-1.2f, -0.4f, 0.f, 0.3f, 1.1f}) {
        // full occlusion = 32 bits, empty = 0, unoccluded visibility = slice total
        const float lo = n - 0.5f * g::kPi, hi = n + 0.5f * g::kPi;
        CHECK(g::popcount(g::occluderBits(lo, hi, n)) == 32);
        CHECK(g::popcount(g::occluderBits(-4.f, 4.f, n)) == 32);
        CHECK(g::occluderBits(0.2f, 0.2f, n) == 0u);
        CHECK(std::fabs(g::maskVisibility(0u, n) - g::horizonVisibility(lo, hi, n)) < 1e-4f);
        CHECK(std::fabs(g::sectorCoord(lo, n)) < 1e-5f && std::fabs(g::sectorCoord(hi, n) - 1.f) < 1e-5f);
        for (int i = 0; i <= 64; ++i) {  // trig-free form = reference
            const float t = -g::kPi + 2.f * g::kPi * float(i) / 64.f;
            CHECK(std::fabs(g::sectorCoordCS(t, std::cos(t), std::sin(t), n) - g::sectorCoord(t, n)) < 1e-4f);
        }
        float prev = -1.f;  // monotonic
        for (int i = 0; i <= 64; ++i) {
            const float x = g::sectorCoord(lo + (hi - lo) * float(i) / 64.f, n);
            CHECK(x >= prev - 1e-6f);
            prev = x;
        }
    }
    // thickness -> infinity: every occluder spans from its front angle to the
    // hemisphere edge, so the mask equals GTAO's horizon result to within one
    // sector per side
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> U(0.f, 1.f);
    int bad = 0;
    for (int it = 0; it < 2000; ++it) {
        const float n = (U(rng) - 0.5f) * 3.0f;
        const float lo = n - 0.5f * g::kPi, hi = n + 0.5f * g::kPi;
        uint32_t mask = 0u;
        float h0 = lo, h1 = hi;  // horizons (side 1 negative, side 0 positive)
        for (int k = 0; k < 6; ++k) {
            const float t1 = U(rng) * g::kPi;  // side 0 front angle in [0, pi]
            const float t0 = -U(rng) * g::kPi;
            mask |= g::occluderBits(t1, hi + 1.f, n);
            mask |= g::occluderBits(lo - 1.f, t0, n);
            h1 = std::min(h1, std::max(t1, 0.f));
            h0 = std::max(h0, std::min(t0, 0.f));
        }
        const float ref = g::horizonVisibility(h0, std::max(h1, h0), n);
        const float got = g::maskVisibility(mask, n);
        if (std::fabs(ref - got) > g::sliceTotal(n) * (1.f / 32.f) + 1e-4f) ++bad;
    }
    CHECK(bad == 0);
}

static void testHaloGuards()
{
    // engine depth (noise 0): XeGTAO's push only
    CHECK(std::fabs(aoCentreZ(5.f, 0.f, 40.f) - 5.f * 0.9992f) < 1e-6f);
    // estimated depth: constant step in inverse depth -> larger relative push far away
    const float nearRel = 1.f - aoCentreZ(1.2f, 0.005f, 40.f) / 1.2f;
    const float farRel = 1.f - aoCentreZ(20.f, 0.005f, 40.f) / 20.f;
    CHECK(nearRel > 0.0008f && nearRel < 0.01f);
    CHECK(farRel > 5.f * nearRel && farRel < 0.2f);
    // the biased centre stays in front of the surface and keeps its order
    CHECK(aoCentreZ(4.f, 0.005f, 40.f) < aoCentreZ(5.f, 0.005f, 40.f));
    // gmod frame (pseudo z): background 4.85 next to a character at 1.17 -> silhouette
    CHECK(aoSilhouette(4.85f, 1.17f, 0.51f, 0.15f, 0.996f));
    // wall / floor crease: floor 1 unit nearer, 27 deg off the view ray -> keep its AO
    CHECK(!aoSilhouette(5.f, 4.f, 0.51f, 0.15f, 0.89f));
    // small steps (inside the radius) never count
    CHECK(!aoSilhouette(5.f, 4.7f, 0.51f, 0.15f, 0.99f));
}

static void testSsr()
{
    namespace r = refrakt::ss::ssr;
    const r::Camera c = r::camera(70.f, 16.f / 9.f, 40.f);
    const r::Mat4 P = r::projection(c), IP = r::invProjection(c);
    // reversed-Z device depth = refrakt inverse depth: near (z = 1) -> 1, far -> 0
    for (float z : {1.f, 3.f, 40.f}) {
        r::Vec4 h = r::mul(P, {0.3f * z, -0.2f * z, z, 1.f});
        float d = h.z / h.w;
        CHECK(std::fabs(d - (c.a + c.b / z)) < 1e-5f);
        r::Vec4 v = r::mul(IP, {h.x / h.w, h.y / h.w, d, 1.f});
        CHECK(std::fabs(v.z / v.w - z) < 1e-3f * z);
        CHECK(std::fabs(v.x / v.w - 0.3f * z) < 1e-3f * z);
    }
    CHECK(std::fabs(c.a + c.b - 1.f) < 1e-6f);
    CHECK(std::fabs(c.a + c.b / 40.f) < 1e-6f);
    // ping-pong: this frame's final radiance / variance / count is next frame's history
    for (uint32_t f = 0; f < 4; ++f) {
        r::PingPong a = r::pingPong(f), b = r::pingPong(f + 1);
        CHECK(a.raw != a.history && a.raw == b.history);
        CHECK(a.varRepro == b.varHist && a.varRepro != a.varHist);
        CHECK(a.countWrite == b.countRead && a.avgWrite == b.avgRead);
    }
    CHECK((r::traceSize(1921, 1081, 1, 1.f).w == 961));
    CHECK((r::traceSize(1920, 1080, 0, 1.f).w == 1920));
    CHECK((r::traceSize(1920, 1080, 0, 0.7f).h == 540));
    CHECK(r::fullMipCount(960, 540) == 10 && r::hierarchyMips(960, 540) == 7 && r::hierarchyMips(3, 2) == 2);
    CHECK(r::sceneRatio(0.f) == 40.f && r::thickness(-1.f, false) > r::thickness(-1.f, true));
    CHECK(r::guardOn(-1, false) && !r::guardOn(-1, true) && r::guardOn(1, true));
    CHECK(r::maxSteps(4, 1080) >= r::maxSteps(4, 2160));
    CHECK(std::fabs(r::fresnel(0.04f, 1.f) - 0.04f) < 1e-6f && std::fabs(r::fresnel(0.04f, 0.f) - 1.f) < 1e-6f);
}

int main()
{
    testSsr();
    testHaloGuards();
    testResolution();
    testDepthSmooth();
    testAtlas();
    testQuality();
    testHistory();
    testSsgiTables();
    testSsgiBitmask();
    if (failures) return EXIT_FAILURE;
    std::puts("screenspace logic: ok");
    return 0;
}
