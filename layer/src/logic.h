// SPDX-License-Identifier: MIT-0
// Pure decision logic of the layer (no Vulkan calls), unit tested in layer/tests.
#pragma once

#include <vulkan/vulkan.h>

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace refrakt::layer {

enum class Mode { Off, Post, Injector };

std::optional<Mode> parseMode(std::string_view s);
const char* modeName(Mode m);

// Mode selection at vkCreateInstance (architecture.md 2.3):
//  REFRAKT_MODE env (if valid) > config [general] mode (if valid) >
//  process name contains "gamescope" -> Post, otherwise Off.
Mode selectMode(const char* envMode, const std::optional<std::string>& configMode,
                std::string_view processName);

// Short process name from /proc/self/cmdline contents: basename (on '/' and '\\')
// of the first NUL-separated argument. Wine/Proton rewrites argv after start, which
// leaves glibc's program_invocation_short_name pointing at garbage ("er-skip").
std::string exeNameFromCmdline(std::string_view cmdline);
// exeNameFromCmdline(/proc/self/cmdline), falling back to program_invocation_short_name.
std::string selfProcessName();

// Extra swapchain usage to request: STORAGE (only if the surface and the
// format's optimal-tiling features allow it) and TRANSFER_SRC|DST (if the surface allows).
VkImageUsageFlags augmentSwapchainUsage(VkImageUsageFlags requested,
                                        VkImageUsageFlags surfaceSupported,
                                        VkFormatFeatureFlags formatFeatures);

// How a swapchain image gets into the RGBA16F working image.
enum class CopyPath {
  None,            // passthrough (unsupported)
  ComputeRGBA8,    // layer compute copy, storage format qualifier rgba8
  ComputeRGB10A2,  // ... rgb10_a2 (A2B10G10R10_UNORM, gamescope)
  ComputeRGBA16F,  // ... rgba16f
  ComputeNoFormat, // ... no qualifier (needs shaderStorageImage{Read,Write}WithoutFormat)
  CoreDirect,      // hand the swapchain image to core's Chain (it blits; graphics queue only)
};
const char* copyPathName(CopyPath p);

struct CopyPathInput {
  // sRGB swapchain created with MUTABLE_FORMAT: pass the UNORM view format
  // (srgbToUnorm) + its features and set srgbViaUnormView (compute paths only).
  VkFormat format = VK_FORMAT_UNDEFINED;
  bool srgbViaUnormView = false;
  VkImageUsageFlags usage = 0;              // actual swapchain usage
  VkFormatFeatureFlags formatFeatures = 0;  // optimal tiling features of `format`
  bool storageWithoutFormat = false;        // both features enabled on the device
  VkQueueFlags queueFlags = 0;              // present queue family
  bool preferCoreDirect = false;            // REFRAKT_COPY_PATH=core-direct (testing): skip compute paths
};
CopyPath chooseCopyPath(const CopyPathInput& in);

bool isSrgbFormat(VkFormat f);
// UNORM alias of an 8-bit sRGB format (same bits, no transfer function), else UNDEFINED.
VkFormat srgbToUnorm(VkFormat f);

// Frames the layer lets be in flight per swapchain (= descriptor ring size
// modules must provide, FrameContext::framesInFlight): the swapchain image
// count clamped to [2, kMaxFramesInFlight]. The layer waits for submission
// k - framesInFlight before recording submission k.
inline constexpr uint32_t kMaxFramesInFlight = 8;
uint32_t framesInFlightFor(uint32_t imageCount);
// True if a submission of `submittedFrame` must be complete before recording
// `frame` (with `inFlight` frames allowed).
inline bool mustRetire(uint64_t submittedFrame, uint64_t frame, uint32_t inFlight) {
  return submittedFrame + inFlight <= frame;
}

// Several swapchains in one vkQueuePresentKHR: one submit per processed
// swapchain, serialised by binary "link" semaphores so every submit (not only
// the first) is ordered after the app's present wait semaphores:
//   job 0 waits on the app semaphores, job j>0 waits on link[j-1];
//   job j signals done[j] (+ link[j] if a job follows).
// Motion-provider (NVOF) timeline waits go on the first job, signals on the last.
struct SubmitPlanEntry {
  bool waitApp = false;   // wait on VkPresentInfoKHR::pWaitSemaphores
  bool waitLink = false;  // wait on the link semaphore of job-1
  bool signalLink = false;
  bool motionWaits = false;
  bool motionSignals = false;
};
std::vector<SubmitPlanEntry> planSubmits(size_t jobs);

// Index of the timestamp/fence slot ring etc.: next parity for the history ping-pong.
inline uint32_t otherParity(uint32_t p) { return p ^ 1u; }

}  // namespace refrakt::layer
