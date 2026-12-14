// SPDX-License-Identifier: MIT-0
#include "hdr.h"

#include <algorithm>
#include <cmath>
#include <string_view>

namespace refrakt::layer {

namespace {
constexpr float m1 = 2610.f / 16384.f, m2 = 2523.f / 4096.f * 128.f;
constexpr float c1 = 3424.f / 4096.f, c2 = 2413.f / 4096.f * 32.f, c3 = 2392.f / 4096.f * 32.f;

bool is10bit(VkFormat f) {
  return f == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || f == VK_FORMAT_A2R10G10B10_UNORM_PACK32;
}
bool isFloat16(VkFormat f) { return f == VK_FORMAT_R16G16B16A16_SFLOAT; }
}  // namespace

bool hdrCapableFormat(VkFormat f) { return is10bit(f) || isFloat16(f); }

VkColorSpaceKHR assumedColorSpace(const char* assume, VkFormat f, VkColorSpaceKHR cs) {
  if (!assume || cs != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) return cs;
  const std::string_view a(assume);
  if (a == "hdr10" && (is10bit(f) || isFloat16(f))) return VK_COLOR_SPACE_HDR10_ST2084_EXT;
  if (a == "scrgb" && isFloat16(f)) return VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT;
  return cs;
}

HdrInfo classifySwapchain(VkFormat format, VkColorSpaceKHR cs) {
  HdrInfo h;
  switch (cs) {
    case VK_COLOR_SPACE_SRGB_NONLINEAR_KHR:
      return h;
    case VK_COLOR_SPACE_HDR10_ST2084_EXT:
      if (is10bit(format) || isFloat16(format)) {
        h.space = refrakt::WorkingSpace::LinearScRGB;
        h.transfer = HdrTransfer::Pq2020;
        h.name = "hdr10-pq";
        return h;
      }
      break;
    case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT:
      if (isFloat16(format)) {
        h.space = refrakt::WorkingSpace::LinearScRGB;
        h.transfer = HdrTransfer::ScRgb;
        h.name = "scrgb";
        return h;
      }
      break;
    default:
      break;
  }
  h.unsupportedHdr = true;  // e.g. HLG, BT2020_LINEAR, DCI-P3, PASS_THROUGH
  h.name = "unknown (treated as sdr)";
  return h;
}

float pqEncode(float y) {
  y = std::max(y, 0.f);
  const float ym = std::pow(y, m1);
  return std::pow((c1 + c2 * ym) / (1.f + c3 * ym), m2);
}

float pqDecode(float e) {
  const float ep = std::pow(std::max(e, 0.f), 1.f / m2);
  return std::pow(std::max(ep - c1, 0.f) / (c2 - c3 * ep), 1.f / m1);
}

void pq2020ToScRgb(float c[3]) {
  float y[3];
  for (int i = 0; i < 3; ++i) y[i] = pqDecode(c[i]) * (10000.f / 80.f);
  c[0] = 1.6605f * y[0] - 0.5876f * y[1] - 0.0728f * y[2];
  c[1] = -0.1246f * y[0] + 1.1329f * y[1] - 0.0083f * y[2];
  c[2] = -0.0182f * y[0] - 0.1006f * y[1] + 1.1187f * y[2];
}

void scRgbToPq2020(float c[3]) {
  const float r = 0.6274f * c[0] + 0.3293f * c[1] + 0.0433f * c[2];
  const float g = 0.0691f * c[0] + 0.9195f * c[1] + 0.0114f * c[2];
  const float b = 0.0164f * c[0] + 0.0880f * c[1] + 0.8956f * c[2];
  c[0] = pqEncode(std::clamp(r * (80.f / 10000.f), 0.f, 1.f));
  c[1] = pqEncode(std::clamp(g * (80.f / 10000.f), 0.f, 1.f));
  c[2] = pqEncode(std::clamp(b * (80.f / 10000.f), 0.f, 1.f));
}

refrakt::ColorEncoding coreDirectEncoding(const HdrInfo& h) {
  return h.transfer == HdrTransfer::Pq2020 ? refrakt::ColorEncoding::Pq2020 : refrakt::ColorEncoding::AsWorking;
}

}  // namespace refrakt::layer
