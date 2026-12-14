// SPDX-License-Identifier: MIT-0
#include "hdr.h"

#include <cmath>
#include <cstdio>

using namespace refrakt::layer;
using refrakt::WorkingSpace;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

int main()
{
    auto h = classifySwapchain(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR);
    CHECK(h.space == WorkingSpace::DisplaySdr && h.transfer == HdrTransfer::None && !h.unsupportedHdr);
    h = classifySwapchain(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT);
    CHECK(h.space == WorkingSpace::LinearScRGB && h.transfer == HdrTransfer::Pq2020);
    h = classifySwapchain(VK_FORMAT_A2R10G10B10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT);
    CHECK(h.transfer == HdrTransfer::Pq2020);
    h = classifySwapchain(VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT);
    CHECK(h.space == WorkingSpace::LinearScRGB && h.transfer == HdrTransfer::ScRgb);
    h = classifySwapchain(VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_HDR10_HLG_EXT);
    CHECK(h.space == WorkingSpace::DisplaySdr && h.unsupportedHdr);
    // below gamescope's WSI layer: assumed colour space
    CHECK(assumedColorSpace(nullptr, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) ==
          VK_COLOR_SPACE_SRGB_NONLINEAR_KHR);
    CHECK(assumedColorSpace("hdr10", VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) ==
          VK_COLOR_SPACE_HDR10_ST2084_EXT);
    CHECK(assumedColorSpace("hdr10", VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) ==
          VK_COLOR_SPACE_SRGB_NONLINEAR_KHR);
    CHECK(assumedColorSpace("scrgb", VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) ==
          VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT);
    CHECK(assumedColorSpace("scrgb", VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) ==
          VK_COLOR_SPACE_SRGB_NONLINEAR_KHR);
    CHECK(assumedColorSpace("hdr10", VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT) ==
          VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT);
    h = classifySwapchain(VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT);
    CHECK(h.unsupportedHdr);  // scRGB needs a float format

    // PQ reference points: 100 nits ~ 0.508, 1000 nits ~ 0.752, 10000 nits = 1.
    CHECK(std::fabs(pqEncode(0.01f) - 0.5081f) < 1e-3f);
    CHECK(std::fabs(pqEncode(0.1f) - 0.7518f) < 1e-3f);
    CHECK(std::fabs(pqEncode(1.f) - 1.f) < 1e-5f);
    CHECK(pqEncode(0.f) < 1e-6f + 7.4e-7f);
    for (float y : {0.0001f, 0.0203f, 0.3f, 0.9f})
        CHECK(std::fabs(pqDecode(pqEncode(y)) - y) < 1e-4f * (1 + y));

    // Full HDR10 round trips (BT.709 scRGB -> PQ/BT.2020 -> scRGB), as the copy
    // shaders and core/shaders/hdr_pq.comp do them. Includes 203-nit paper white,
    // a 1000-nit highlight, a saturated colour and near-black.
    {
        const float cases[][3] = {{2.5375f, 2.5375f, 2.5375f}, {12.5f, 12.5f, 12.5f}, {8.f, 1.f, 0.25f},
                                  {0.01f, 0.02f, 0.005f}, {0.5f, 0.3f, 0.9f}, {100.f, 50.f, 20.f}};
        for (const auto& in : cases) {
            float c[3] = {in[0], in[1], in[2]};
            scRgbToPq2020(c);
            for (float v : c) CHECK(v >= 0.f && v <= 1.f);
            pq2020ToScRgb(c);
            for (int i = 0; i < 3; ++i) CHECK(std::fabs(c[i] - in[i]) < 3e-3f * (1.f + in[i]));
        }
        // 203 nits grey encodes to PQ ~0.58 (BT.2408 reference white).
        float w[3] = {2.5375f, 2.5375f, 2.5375f};
        scRgbToPq2020(w);
        CHECK(std::fabs(w[0] - 0.5806f) < 2e-3f && std::fabs(w[1] - w[0]) < 1e-3f);
    }
    CHECK(coreDirectEncoding(classifySwapchain(VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                                               VK_COLOR_SPACE_HDR10_ST2084_EXT)) == refrakt::ColorEncoding::Pq2020);
    CHECK(coreDirectEncoding(classifySwapchain(VK_FORMAT_R16G16B16A16_SFLOAT,
                                               VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT)) ==
          refrakt::ColorEncoding::AsWorking);
    CHECK(coreDirectEncoding(classifySwapchain(VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)) ==
          refrakt::ColorEncoding::AsWorking);

    if (g_fail) {
        std::fprintf(stderr, "layer_hdr: %d failures\n", g_fail);
        return 1;
    }
    std::printf("layer_hdr: ok\n");
    return 0;
}
