// SPDX-License-Identifier: MIT-0
#include "logic.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <fstream>
#include <iterator>

namespace refrakt::layer {

static std::string lowerTrim(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

std::optional<Mode> parseMode(std::string_view s) {
  const std::string v = lowerTrim(s);
  if (v == "off" || v == "0" || v == "false" || v == "none") return Mode::Off;
  if (v == "post" || v == "on" || v == "1") return Mode::Post;
  if (v == "injector" || v == "inject") return Mode::Injector;
  return std::nullopt;
}

const char* modeName(Mode m) {
  switch (m) {
    case Mode::Off: return "off";
    case Mode::Post: return "post";
    case Mode::Injector: return "injector";
  }
  return "?";
}

Mode selectMode(const char* envMode, const std::optional<std::string>& configMode,
                std::string_view processName) {
  if (envMode && *envMode)
    if (auto m = parseMode(envMode)) return *m;
  if (configMode)
    if (auto m = parseMode(*configMode)) return *m;
  if (processName.find("gamescope") != std::string_view::npos) return Mode::Post;
  return Mode::Off;
}

VkImageUsageFlags augmentSwapchainUsage(VkImageUsageFlags requested,
                                        VkImageUsageFlags surfaceSupported,
                                        VkFormatFeatureFlags formatFeatures) {
  VkImageUsageFlags u = requested;
  if ((surfaceSupported & VK_IMAGE_USAGE_STORAGE_BIT) &&
      (formatFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT))
    u |= VK_IMAGE_USAGE_STORAGE_BIT;
  if ((surfaceSupported & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
      (formatFeatures & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT))
    u |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  if ((surfaceSupported & VK_IMAGE_USAGE_TRANSFER_DST_BIT) &&
      (formatFeatures & VK_FORMAT_FEATURE_TRANSFER_DST_BIT))
    u |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  return u;
}

const char* copyPathName(CopyPath p) {
  switch (p) {
    case CopyPath::None: return "none";
    case CopyPath::ComputeRGBA8: return "compute-rgba8";
    case CopyPath::ComputeRGB10A2: return "compute-rgb10a2";
    case CopyPath::ComputeRGBA16F: return "compute-rgba16f";
    case CopyPath::ComputeNoFormat: return "compute-noformat";
    case CopyPath::CoreDirect: return "core-direct";
  }
  return "?";
}

bool isSrgbFormat(VkFormat f) {
  switch (f) {
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_R8G8B8_SRGB:
    case VK_FORMAT_B8G8R8_SRGB:
      return true;
    default:
      return false;
  }
}

VkFormat srgbToUnorm(VkFormat f) {
  switch (f) {
    case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    case VK_FORMAT_R8G8B8_SRGB: return VK_FORMAT_R8G8B8_UNORM;
    case VK_FORMAT_B8G8R8_SRGB: return VK_FORMAT_B8G8R8_UNORM;
    default: return VK_FORMAT_UNDEFINED;
  }
}

uint32_t framesInFlightFor(uint32_t imageCount) {
  return std::clamp<uint32_t>(imageCount, 2, kMaxFramesInFlight);
}

std::vector<SubmitPlanEntry> planSubmits(size_t jobs) {
  std::vector<SubmitPlanEntry> p(jobs);
  for (size_t j = 0; j < jobs; ++j) {
    p[j].waitApp = j == 0;
    p[j].waitLink = j > 0;
    p[j].signalLink = j + 1 < jobs;
    p[j].motionWaits = j == 0;
    p[j].motionSignals = j + 1 == jobs;
  }
  return p;
}

CopyPath chooseCopyPath(const CopyPathInput& in) {
  // sRGB swapchains: blits would linearise and there are no sRGB storage views;
  // the contract wants sRGB-encoded values. Only the compute path through a
  // UNORM view of a MUTABLE_FORMAT swapchain keeps the bits untouched.
  if (isSrgbFormat(in.format)) return CopyPath::None;

  const bool compute = (in.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
  const bool storage = (in.usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
                       (in.formatFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT);
  if (compute && storage && !in.preferCoreDirect) {
    switch (in.format) {
      case VK_FORMAT_R8G8B8A8_UNORM: return CopyPath::ComputeRGBA8;
      case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return CopyPath::ComputeRGB10A2;
      case VK_FORMAT_R16G16B16A16_SFLOAT: return CopyPath::ComputeRGBA16F;
      default:
        if (in.storageWithoutFormat) return CopyPath::ComputeNoFormat;
        break;
    }
  }
  // vkCmdBlitImage needs a graphics queue (gamescope may present on a
  // compute-only queue).
  const VkImageUsageFlags xfer = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  const VkFormatFeatureFlags blit = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
  if (in.srgbViaUnormView) return CopyPath::None;  // a blit would sRGB-decode
  if ((in.queueFlags & VK_QUEUE_GRAPHICS_BIT) && (in.usage & xfer) == xfer &&
      (in.formatFeatures & blit) == blit)
    return CopyPath::CoreDirect;
  return CopyPath::None;
}

std::string exeNameFromCmdline(std::string_view cmdline) {
  std::string_view a0 = cmdline.substr(0, cmdline.find('\0'));
  // Wine may present the whole Windows command line as one argument
  std::string low(a0);
  std::transform(low.begin(), low.end(), low.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (const size_t p = low.find(".exe "); p != std::string::npos) a0 = a0.substr(0, p + 4);
  const size_t s = a0.find_last_of("/\\");
  return std::string(s == std::string_view::npos ? a0 : a0.substr(s + 1));
}

std::string selfProcessName() {
  std::ifstream f("/proc/self/cmdline", std::ios::binary);
  std::string cmd((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::string n = exeNameFromCmdline(cmd);
#ifdef __GLIBC__
  if (n.empty() && program_invocation_short_name) n = program_invocation_short_name;
#endif
  return n;
}

}  // namespace refrakt::layer
