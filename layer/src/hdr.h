// SPDX-License-Identifier: MIT-0
// HDR swapchain detection (pure, unit tested in layer/tests/test_hdr.cpp).
#pragma once

#include <refrakt/frame.h>

#include <vulkan/vulkan.h>

#include <cstdint>

namespace refrakt::layer {

// Transfer applied by the copy_in / copy_out shaders (spec constant 1).
enum class HdrTransfer : int32_t {
  None = 0,    // SDR: copy as is
  Pq2020 = 1,  // HDR10: PQ (ST 2084) + BT.2020 primaries <-> linear scRGB (BT.709, 1 = 80 nits)
  ScRgb = 2,   // already linear scRGB (EXTENDED_SRGB_LINEAR + float format): copy, no clamp
};

struct HdrInfo {
  refrakt::WorkingSpace space = refrakt::WorkingSpace::DisplaySdr;
  HdrTransfer transfer = HdrTransfer::None;
  bool unsupportedHdr = false;  // an HDR colour space we don't convert (passed as SDR, logged)
  const char* name = "sdr";
};

HdrInfo classifySwapchain(VkFormat format, VkColorSpaceKHR colorSpace);

// Colour space to assume when refrakt sits *below* gamescope's WSI layer: that
// layer always hands SRGB_NONLINEAR down to the driver, so the app's real colour
// space is lost. `assume` = REFRAKT_HDR_COLORSPACE: "hdr10" (10-bit or RGBA16F
// swapchains are HDR10 PQ), "scrgb" (RGBA16F is scRGB), anything else / null =
// keep `cs`. Only SRGB_NONLINEAR is rewritten.
VkColorSpaceKHR assumedColorSpace(const char* assume, VkFormat format, VkColorSpaceKHR cs);
// True if `format` could carry HDR under a forced sRGB colour space.
bool hdrCapableFormat(VkFormat format);

// Reference transfer functions (CPU copies of the shader maths, for tests).
float pqEncode(float nitsOver10000);  // linear [0,1] (1 = 10000 nits) -> PQ signal
float pqDecode(float signal);         // inverse

// Full HDR10 transfer as done on the GPU (copy shaders, core/shaders/hdr_pq.comp):
// PQ/BT.2020 signal <-> linear scRGB (BT.709, 1 = 80 nits). In place, rgb[3].
void pq2020ToScRgb(float rgb[3]);
void scRgbToPq2020(float rgb[3]);

// FrameContext::colorEncoding for the CoreDirect path (core converts HDR10 itself).
refrakt::ColorEncoding coreDirectEncoding(const HdrInfo& h);

}  // namespace refrakt::layer
