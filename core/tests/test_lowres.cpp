// SPDX-License-Identifier: MIT-0
// Low-resolution effect helpers, frame ring sizing, stats counters.
#include "check.h"

#include <refrakt/chain.h>
#include <refrakt/frame.h>
#include <refrakt/stats.h>

#include <cmath>
#include <limits>

using namespace refrakt;

int main()
{
    // resolution scale clamping
    CHECK(clampResolutionScale(1.0f) == 1.0f);
    CHECK(clampResolutionScale(0.5f) == 0.5f);
    CHECK(clampResolutionScale(0.01f) == kMinResolutionScale);
    CHECK(clampResolutionScale(0.0f) == 1.0f);
    CHECK(clampResolutionScale(-1.0f) == 1.0f);
    CHECK(clampResolutionScale(2.0f) == 1.0f);
    CHECK(clampResolutionScale(std::numeric_limits<float>::quiet_NaN()) == 1.0f);
    CHECK(wantsLowRes(0.5f));
    CHECK(!wantsLowRes(1.0f));
    CHECK(!wantsLowRes(0.0f));

    // extents
    auto eq = [](VkExtent2D a, uint32_t w, uint32_t h) { return a.width == w && a.height == h; };
    CHECK(eq(lowResExtent({3840, 2160}, 0.5f), 1920, 1080));
    CHECK(eq(lowResExtent({1281, 721}, 0.5f), 641, 361));
    CHECK(eq(lowResExtent({1, 1}, 0.5f), 1, 1));
    CHECK(eq(lowResExtent({0, 0}, 0.5f), 0, 0));
    CHECK(eq(lowResExtent({1920, 1080}, 1.0f), 1920, 1080));
    CHECK(eq(lowResExtent({1920, 1080}, 0.25f), 480, 270));

    // ring sizing from FrameContext::framesInFlight
    FrameContext ctx;
    CHECK_EQ(frameRingSize(ctx), 8u);
    ctx.framesInFlight = 3;
    CHECK_EQ(frameRingSize(ctx), 3u);
    CHECK_EQ(frameRingSize(ctx, 4), 4u);
    ctx.framesInFlight = 1;
    CHECK_EQ(frameRingSize(ctx), 2u);

    // stats.json counters
    Stats s;
    s.presents = 42;
    s.processed = 40;
    const std::string j = statsToJson(s);
    CHECK(j.find("\"presents\": 42") != std::string::npos);
    CHECK(j.find("\"processed\": 40") != std::string::npos);

    if (g_failures) return 1;
    std::puts("core lowres: all tests passed");
    return 0;
}
