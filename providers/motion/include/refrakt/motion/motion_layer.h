// SPDX-License-Identifier: MIT-0
// Layer-facing hooks of the motion provider ("motion").
//
// The provider has two backends:
//   * VK_NV_optical_flow (NVOF) on a dedicated OPTICAL_FLOW queue, needs the
//     device to be created with the extension, its feature, timeline semaphores,
//     the synchronization2 extension (not its feature) and one extra queue -> the layer must call the hooks below.
//   * a vendor-neutral compute fallback recorded entirely into ctx.cmd; needs
//     only onDeviceCreated() (for the function table).
//
// Layer integration (all calls are cheap, thread-safe, never throw):
//
//   vkCreateDevice(phys, pCreateInfo, ...):
//     refrakt::motion::DeviceCreatePatch mp;                // must outlive the call
//     const VkDeviceCreateInfo* ci = mp.apply(instance, nextGipa, phys, *pCreateInfo);
//     VkResult r = nextCreateDevice(phys, ci, pAllocator, pDevice);
//     if (r != VK_SUCCESS && mp.modified()) {               // retry untouched
//       mp.markFallback(); r = nextCreateDevice(phys, pCreateInfo, pAllocator, pDevice);
//     }
//     if (r == VK_SUCCESS)
//       refrakt::motion::onDeviceCreated(*pDevice, phys, instance, nextGipa, nextGdpa,
//                                         setDeviceLoaderData, &mp);
//   (Patches can be chained: pass the output of latency::DeviceCreatePatch as `in`.)
//
//   vkDestroyDevice(dev): refrakt::motion::onDeviceDestroyed(dev);  // before down-chain call,
//     after all Provider instances of that device were destroyed.
//
//   per frame, when submitting the command buffer that contains Provider::record():
//     refrakt::motion::SubmitSync s;
//     refrakt::motion::collectSubmitSync(dev, s);   // append to your submit (timeline values!)
//     nextQueueSubmit(...);                         // VkTimelineSemaphoreSubmitInfo for values
//     refrakt::motion::afterSubmit(dev, result == VK_SUCCESS);
//   If the layer never calls collectSubmitSync, the provider notices and uses the
//   compute fallback.
//
// Same-frame NVOF (optional; without it NVOF motion is ONE FRAME LATE):
//   The frame is submitted in two parts so the OF queue can consume this frame's
//   luma before the rest of this frame runs:
//     pre  = [everything that writes ctx.color (copy-in)] + s.preCommandBuffers
//            (the provider's luma prologue); waits s.preWait*, signals s.preSignal*
//     OF   = submitted by afterPreSubmit(): waits pre, signals its own timeline
//     main = [the frame command buffer containing Provider::record()]; waits s.wait*
//            (afterPreSubmit appended the OF waits), signals s.signal*
//   Layer side, per frame:
//     refrakt::motion::beginFrame(dev, splitAvailable);  // same thread, before Chain::recordFrame
//       splitAvailable = true only if the layer will do the two-part submit for the
//       command buffer recorded next AND ctx.color holds this frame's input at the end
//       of the pre part (the chain works in place on ctx.color; nothing in the main
//       command buffer before the providers changes it).
//     ... record ...
//     SubmitSync s; collectSubmitSync(dev, s);
//     if (!s.preCommandBuffers.empty()) {
//       r = vkQueueSubmit(pre: [layerPreCmd, s.preCommandBuffers...], waits: app + s.preWait*,
//                         signals: s.preSignal* (timeline values));
//       afterPreSubmit(dev, r == VK_SUCCESS, s);   // ALWAYS call when preCommandBuffers was non-empty
//       vkQueueSubmit(main: [cmd], waits: s.wait*, signals: done + s.signal*);
//     } else { single submit as above }
//     afterSubmit(dev, ok);
//   Without beginFrame(dev, true) (or with REFRAKT_MOTION_SAMEFRAME=0) preCommandBuffers
//   stays empty and the one-frame-late hand-off is used. Fail-open: a failed pre/OF
//   submit leaves the main submit without OF waits (stale motion for one frame).
#pragma once

#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include <cstdint>
#include <string>
#include <vector>

namespace refrakt::motion {

// Device capabilities relevant to the patch (pure data, filled from Vulkan or tests).
struct DeviceCaps {
  std::vector<std::string> extensions;              // available device extensions
  std::vector<VkQueueFamilyProperties> queueFamilies;
  bool opticalFlowFeature = false;                  // VkPhysicalDeviceOpticalFlowFeaturesNV
  uint32_t apiVersion = VK_API_VERSION_1_0;
};

class DeviceCreatePatch {
 public:
  // Queries `phys` through the next layer's vkGetInstanceProcAddr and patches.
  // Returns &in when nothing is changed. `want=false` disables NVOF entirely.
  const VkDeviceCreateInfo* apply(VkInstance instance, PFN_vkGetInstanceProcAddr gipa,
                                  VkPhysicalDevice phys, const VkDeviceCreateInfo& in,
                                  bool want = true);
  // Pure variant (unit tests): same logic on given caps.
  const VkDeviceCreateInfo* applyWith(const VkDeviceCreateInfo& in, const DeviceCaps& caps);

  bool modified() const { return modified_; }
  bool opticalFlowEnabled() const { return ofEnabled_; }
  uint32_t ofQueueFamily() const { return ofFamily_; }
  uint32_t ofQueueIndex() const { return ofIndex_; }
  void markFallback() { ofEnabled_ = false; }

  DeviceCreatePatch() = default;
  DeviceCreatePatch(const DeviceCreatePatch&) = delete;
  DeviceCreatePatch& operator=(const DeviceCreatePatch&) = delete;

 private:
  VkDeviceCreateInfo ci_{};
  std::vector<std::string> ownedNames_;
  std::vector<const char*> names_;
  std::vector<VkDeviceQueueCreateInfo> queues_;
  std::vector<std::vector<float>> prios_;
  VkPhysicalDeviceOpticalFlowFeaturesNV of_{};
  VkPhysicalDeviceTimelineSemaphoreFeatures timeline_{};
  bool modified_ = false, ofEnabled_ = false;
  uint32_t ofFamily_ = UINT32_MAX, ofIndex_ = 0;
};

// Backend choice: $REFRAKT_MOTION_BACKEND, else refrakt.ini
// [provider.motion] backend, else Auto. Values: compute, nvof, auto (= same-frame
// NVOF perf fast while the device has it, the frame submit can be split and the
// measured same-frame stall p95 stays <= min(auto_max_stall_ms 4, auto_stall_frac
// 0.25 x frame interval); else compute; docs/motion-results.md). Unknown -> Compute.
enum class BackendChoice { Compute, Nvof, Auto };
inline BackendChoice parseBackendChoice(const char* env, const char* cfg) {
  const char* v = env && *env ? env : cfg;
  if (!v) return BackendChoice::Auto;
  const std::string s(v);
  if (s == "nvof") return BackendChoice::Nvof;
  if (s == "auto") return BackendChoice::Auto;
  return BackendChoice::Compute;
}

void onDeviceCreated(VkDevice device, VkPhysicalDevice phys, VkInstance instance,
                     PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa,
                     PFN_vkSetDeviceLoaderData setLoaderData, const DeviceCreatePatch* patch);
void onDeviceDestroyed(VkDevice device);

struct SubmitSync {
  // main (frame) submit
  std::vector<VkSemaphore> waitSemaphores;
  std::vector<uint64_t> waitValues;
  std::vector<VkPipelineStageFlags> waitStages;
  std::vector<VkSemaphore> signalSemaphores;
  std::vector<uint64_t> signalValues;
  // same-frame split only (empty otherwise): the pre submit
  std::vector<VkCommandBuffer> preCommandBuffers;  // submit after the layer's own pre cmd
  std::vector<VkSemaphore> preWaitSemaphores;
  std::vector<uint64_t> preWaitValues;
  std::vector<VkPipelineStageFlags> preWaitStages;
  std::vector<VkSemaphore> preSignalSemaphores;
  std::vector<uint64_t> preSignalValues;
  void clear() {
    waitSemaphores.clear(); waitValues.clear(); waitStages.clear();
    signalSemaphores.clear(); signalValues.clear();
    preCommandBuffers.clear(); preWaitSemaphores.clear(); preWaitValues.clear();
    preWaitStages.clear(); preSignalSemaphores.clear(); preSignalValues.clear();
  }
};

// Tells the providers of `device` whether the frame recorded next on THIS thread
// will be submitted split (see "Same-frame NVOF" above). Thread-local, per device.
void beginFrame(VkDevice device, bool splitAvailable);

// Append the motion provider's waits/signals for the frame submission (all
// timeline semaphores). Call right before the layer's frame vkQueueSubmit.
void collectSubmitSync(VkDevice device, SubmitSync& out);
// Split only: call right after the pre submit (also when it failed). Submits the
// same-frame optical-flow jobs and, for each one that reached the OF queue,
// appends its wait to s.wait* (the main submit must wait on it).
void afterPreSubmit(VkDevice device, bool submitted, SubmitSync& s);
// Call right after the main submit; submits pending (one-frame-late) OF work.
void afterSubmit(VkDevice device, bool submitted);

// What the motion provider of `device` actually runs (the last provider that
// recorded a frame). For logs and evaluation harnesses. false = nothing recorded yet.
struct MotionStatus {
  const char* backend = "none";   // "nvof" | "compute"
  uint32_t lumaDiv = 0;           // luma = working res / lumaDiv
  uint32_t gridPx = 0;            // NVOF output grid (1,2,4,8) or compute block (8), luma px
  const char* perf = "";          // NVOF "slow" | "medium" | "fast" ("" for compute)
  bool hints = false;             // NVOF temporal hints (4 sessions)
  bool cost = false;              // NVOF cost output feeds the cell confidence
  bool sameFrame = false;         // last frame's motion came from this frame's luma
  bool smooth = false;            // low-confidence vectors -> neighbourhood / global
  bool texConf = false;           // local texture energy in the cell confidence
  bool cellConfOut = false;       // output2() also multiplied by the cell confidence
  uint64_t frames = 0;            // frames recorded by that provider
  float ofExecMs = -1.0f;         // NVOF GPU time (fwd+bwd), running average; -1 unknown
  float stallMs = -1.0f;          // same-frame: frame-queue gap (luma done -> OF result copied)
  float stallP50Ms = -1.0f;       // same-frame stall percentiles over the last 240 frames
  float stallP95Ms = -1.0f;
};
bool queryStatus(VkDevice device, MotionStatus& out);

}  // namespace refrakt::motion
