// SPDX-License-Identifier: MIT-0
// Unit tests for the layer's pure decision logic.
#include "logic.h"

#include <cstdio>
#include <cstdlib>

using namespace refrakt::layer;

static int g_fail = 0;
#define CHECK(x)                                                    \
  do {                                                              \
    if (!(x)) {                                                     \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); \
      ++g_fail;                                                     \
    }                                                               \
  } while (0)

int main() {
  // --- mode
  CHECK(parseMode(" Post ") == Mode::Post);
  CHECK(parseMode("off") == Mode::Off);
  CHECK(parseMode("injector") == Mode::Injector);
  CHECK(!parseMode("bogus"));
  CHECK(selectMode(nullptr, std::nullopt, "gamescope") == Mode::Post);
  CHECK(selectMode(nullptr, std::nullopt, "gamescope-wl") == Mode::Post);
  CHECK(selectMode(nullptr, std::nullopt, "sober") == Mode::Off);
  CHECK(selectMode("off", std::nullopt, "gamescope") == Mode::Off);
  CHECK(selectMode("post", std::nullopt, "vkcube") == Mode::Post);
  CHECK(selectMode("garbage", std::string("post"), "x") == Mode::Post);  // invalid env ignored
  CHECK(selectMode("", std::string("off"), "gamescope") == Mode::Off);

  // --- usage augmentation
  const VkImageUsageFlags color = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  const VkImageUsageFlags all = color | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  const VkFormatFeatureFlags ff = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
                                  VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
  CHECK(augmentSwapchainUsage(color, all, ff) == all);
  CHECK(augmentSwapchainUsage(color, all, ff & ~VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) ==
        (all & ~VK_IMAGE_USAGE_STORAGE_BIT));
  CHECK(augmentSwapchainUsage(color, color, ff) == color);

  // --- copy path: gamescope's measured swapchain on a compute-only queue
  CopyPathInput in;
  in.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
  in.usage = all;
  in.formatFeatures = ff | VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
  in.queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
  CHECK(chooseCopyPath(in) == CopyPath::ComputeRGB10A2);
  in.format = VK_FORMAT_B8G8R8A8_UNORM;
  CHECK(chooseCopyPath(in) == CopyPath::None);  // no graphics, no formatless storage
  in.storageWithoutFormat = true;
  CHECK(chooseCopyPath(in) == CopyPath::ComputeNoFormat);
  in.usage = color | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  CHECK(chooseCopyPath(in) == CopyPath::None);
  in.queueFlags |= VK_QUEUE_GRAPHICS_BIT;
  CHECK(chooseCopyPath(in) == CopyPath::CoreDirect);
  in.format = VK_FORMAT_B8G8R8A8_SRGB;
  CHECK(chooseCopyPath(in) == CopyPath::None);
  in.format = VK_FORMAT_R8G8B8A8_UNORM;
  in.usage = all;
  CHECK(chooseCopyPath(in) == CopyPath::ComputeRGBA8);
  in.format = VK_FORMAT_R16G16B16A16_SFLOAT;
  CHECK(chooseCopyPath(in) == CopyPath::ComputeRGBA16F);
  CHECK(otherParity(0) == 1 && otherParity(1) == 0);

  // --- sRGB via a UNORM view of a MUTABLE_FORMAT swapchain
  CHECK(srgbToUnorm(VK_FORMAT_B8G8R8A8_SRGB) == VK_FORMAT_B8G8R8A8_UNORM);
  CHECK(srgbToUnorm(VK_FORMAT_R8G8B8A8_SRGB) == VK_FORMAT_R8G8B8A8_UNORM);
  CHECK(srgbToUnorm(VK_FORMAT_R8G8B8A8_UNORM) == VK_FORMAT_UNDEFINED);
  in.format = VK_FORMAT_R8G8B8A8_UNORM;
  in.srgbViaUnormView = true;
  CHECK(chooseCopyPath(in) == CopyPath::ComputeRGBA8);
  in.format = VK_FORMAT_B8G8R8A8_UNORM;
  CHECK(chooseCopyPath(in) == CopyPath::ComputeNoFormat);
  in.storageWithoutFormat = false;
  CHECK(chooseCopyPath(in) == CopyPath::None);  // never CoreDirect (blit decodes sRGB)
  in.srgbViaUnormView = false;
  CHECK(chooseCopyPath(in) == CopyPath::CoreDirect);

  // --- frames in flight
  CHECK(framesInFlightFor(0) == 2);
  CHECK(framesInFlightFor(3) == 3);
  CHECK(framesInFlightFor(16) == kMaxFramesInFlight);
  CHECK(mustRetire(5, 8, 3));
  CHECK(!mustRetire(6, 8, 3));

  // --- several swapchains in one present
  CHECK(planSubmits(0).empty());
  {
    auto p = planSubmits(1);
    CHECK(p[0].waitApp && !p[0].waitLink && !p[0].signalLink && p[0].motionWaits && p[0].motionSignals);
  }
  {
    auto p = planSubmits(3);
    CHECK(p[0].waitApp && !p[0].waitLink && p[0].signalLink && p[0].motionWaits && !p[0].motionSignals);
    CHECK(!p[1].waitApp && p[1].waitLink && p[1].signalLink && !p[1].motionWaits && !p[1].motionSignals);
    CHECK(!p[2].waitApp && p[2].waitLink && !p[2].signalLink && p[2].motionSignals);
  }

  using namespace std::string_view_literals;
  CHECK(exeNameFromCmdline("/usr/bin/vkcube\0--x\0"sv) == "vkcube");
  CHECK(exeNameFromCmdline("Z:\\g\\bin\\x64\\Cyberpunk2077.exe\0--launcher-skip\0"sv) == "Cyberpunk2077.exe");
  CHECK(exeNameFromCmdline("C:\\Program Files\\G\\Game.EXE --x -y"sv) == "Game.EXE");
  CHECK(exeNameFromCmdline(""sv).empty());
  CHECK(!selfProcessName().empty());

  if (g_fail) return EXIT_FAILURE;
  std::puts("layer logic: all tests passed");
  return EXIT_SUCCESS;
}
