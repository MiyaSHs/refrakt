// SPDX-License-Identifier: MIT-0
#include "refrakt/latency/nv_low_latency.h"

#include "refrakt/latency/frame_limiter.h"

namespace refrakt::latency {

NvLowLatencyFns NvLowLatencyFns::fromGetDeviceProcAddr(VkDevice dev, PFN_vkGetDeviceProcAddr gdpa) {
  NvLowLatencyFns f;
  if (!gdpa || dev == VK_NULL_HANDLE) return f;
#define LOAD(member, name) f.member = reinterpret_cast<decltype(f.member)>(gdpa(dev, name))
  LOAD(setLatencySleepModeNV, "vkSetLatencySleepModeNV");
  LOAD(latencySleepNV, "vkLatencySleepNV");
  LOAD(setLatencyMarkerNV, "vkSetLatencyMarkerNV");
  LOAD(getLatencyTimingsNV, "vkGetLatencyTimingsNV");
  LOAD(createSemaphore, "vkCreateSemaphore");
  LOAD(destroySemaphore, "vkDestroySemaphore");
  LOAD(waitSemaphores, "vkWaitSemaphores");
  if (!f.waitSemaphores) LOAD(waitSemaphores, "vkWaitSemaphoresKHR");
#undef LOAD
  return f;
}

bool NvLowLatency::init(VkDevice device, const NvLowLatencyFns& fns, bool extensionEnabled) {
  destroy();
  if (!extensionEnabled || device == VK_NULL_HANDLE || !fns.complete()) return false;
  device_ = device;
  fn_ = fns;
  VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  type.initialValue = 0;
  VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  ci.pNext = &type;
  if (fn_.createSemaphore(device_, &ci, nullptr, &timeline_) != VK_SUCCESS) {
    timeline_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
    return false;
  }
  value_ = 0;
  ok_ = true;
  return true;
}

void NvLowLatency::destroy() {
  if (timeline_ != VK_NULL_HANDLE && fn_.destroySemaphore)
    fn_.destroySemaphore(device_, timeline_, nullptr);
  timeline_ = VK_NULL_HANDLE;
  device_ = VK_NULL_HANDLE;
  modes_.clear();
  ok_ = false;
}

VkResult NvLowLatency::setMode(VkSwapchainKHR sc, const NvSleepMode& mode) {
  if (!ok_ || sc == VK_NULL_HANDLE) return VK_ERROR_FEATURE_NOT_PRESENT;
  VkLatencySleepModeInfoNV info{VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV};
  info.lowLatencyMode = mode.lowLatency ? VK_TRUE : VK_FALSE;
  info.lowLatencyBoost = mode.boost ? VK_TRUE : VK_FALSE;
  info.minimumIntervalUs = mode.minimumIntervalUs;
  VkResult r = fn_.setLatencySleepModeNV(device_, sc, &info);
  if (r == VK_SUCCESS && mode.lowLatency)
    modes_[sc] = mode;
  else
    modes_.erase(sc);
  return r;
}

void NvLowLatency::disable(VkSwapchainKHR sc) {
  if (!ok_ || sc == VK_NULL_HANDLE) return;
  VkLatencySleepModeInfoNV info{VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV};
  fn_.setLatencySleepModeNV(device_, sc, &info);
  modes_.erase(sc);
}

void NvLowLatency::forgetSwapchain(VkSwapchainKHR sc) { modes_.erase(sc); }

VkResult NvLowLatency::sleep(VkSwapchainKHR sc, uint64_t timeoutNs) {
  if (!ok_ || modes_.find(sc) == modes_.end()) return VK_SUCCESS;
  const Nanos t0 = monotonicNowNs();
  const uint64_t target = ++value_;
  VkLatencySleepInfoNV info{VK_STRUCTURE_TYPE_LATENCY_SLEEP_INFO_NV};
  info.signalSemaphore = timeline_;
  info.value = target;
  VkResult r = fn_.latencySleepNV(device_, sc, &info);
  if (r != VK_SUCCESS) {
    --value_;  // nothing will signal this value
    return r;
  }
  VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
  wi.semaphoreCount = 1;
  wi.pSemaphores = &timeline_;
  wi.pValues = &target;
  r = fn_.waitSemaphores(device_, &wi, timeoutNs);
  if (r == VK_TIMEOUT) ++timeouts_;
  lastSleepMs_ = double(monotonicNowNs() - t0) / 1e6;
  return r == VK_TIMEOUT ? VK_SUCCESS : r;
}

void NvLowLatency::marker(VkSwapchainKHR sc, uint64_t presentId, VkLatencyMarkerNV m) {
  if (!ok_ || !fn_.setLatencyMarkerNV || modes_.find(sc) == modes_.end()) return;
  VkSetLatencyMarkerInfoNV info{VK_STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO_NV};
  info.presentID = presentId;
  info.marker = m;
  fn_.setLatencyMarkerNV(device_, sc, &info);
}

}  // namespace refrakt::latency
