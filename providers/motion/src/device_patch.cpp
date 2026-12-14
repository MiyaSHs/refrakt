// SPDX-License-Identifier: MIT-0
// vkCreateDevice patch: enable VK_NV_optical_flow + one OF queue (pure logic,
// no dependency on core so it is unit-testable).
#include <cstring>

#include "refrakt/motion/motion_layer.h"

namespace refrakt::motion {
namespace {

bool hasExt(const std::vector<std::string>& list, const char* name) {
  for (auto& e : list)
    if (e == name) return true;
  return false;
}

VkBaseOutStructure* findInChain(const void* pNext, VkStructureType t) {
  auto* p = static_cast<const VkBaseOutStructure*>(pNext);
  while (p) {
    if (p->sType == t) return const_cast<VkBaseOutStructure*>(p);
    p = p->pNext;
  }
  return nullptr;
}

// Prefer a dedicated OF family (no graphics/compute), else any with the bit.
uint32_t pickOfFamily(const std::vector<VkQueueFamilyProperties>& fams) {
  uint32_t any = UINT32_MAX;
  for (uint32_t i = 0; i < fams.size(); ++i) {
    if (!(fams[i].queueFlags & VK_QUEUE_OPTICAL_FLOW_BIT_NV) || fams[i].queueCount == 0) continue;
    if (!(fams[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) return i;
    if (any == UINT32_MAX) any = i;
  }
  return any;
}

}  // namespace

const VkDeviceCreateInfo* DeviceCreatePatch::applyWith(const VkDeviceCreateInfo& in,
                                                       const DeviceCaps& caps) {
  modified_ = false;
  ofEnabled_ = false;
  if (!caps.opticalFlowFeature || !hasExt(caps.extensions, VK_NV_OPTICAL_FLOW_EXTENSION_NAME))
    return &in;
  bool timelineOk = caps.apiVersion >= VK_API_VERSION_1_2 ||
                    hasExt(caps.extensions, VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
  bool sync2Ok = caps.apiVersion >= VK_API_VERSION_1_3 ||
                 hasExt(caps.extensions, VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
  if (!timelineOk || !sync2Ok) return &in;
  uint32_t fam = pickOfFamily(caps.queueFamilies);
  if (fam == UINT32_MAX) return &in;

  // --- queues
  queues_.assign(in.pQueueCreateInfos, in.pQueueCreateInfos + in.queueCreateInfoCount);
  prios_.clear();
  prios_.reserve(queues_.size() + 1);
  bool placed = false;
  for (auto& q : queues_) {
    if (q.queueFamilyIndex != fam) continue;
    if (q.flags != 0 || q.queueCount >= caps.queueFamilies[fam].queueCount) return &in;
    prios_.emplace_back(q.pQueuePriorities, q.pQueuePriorities + q.queueCount);
    prios_.back().push_back(0.5f);
    ofIndex_ = q.queueCount;
    q.queueCount += 1;
    q.pQueuePriorities = prios_.back().data();
    placed = true;
  }
  if (!placed) {
    prios_.push_back({0.5f});
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueFamilyIndex = fam;
    q.queueCount = 1;
    q.pQueuePriorities = prios_.back().data();
    queues_.push_back(q);
    ofIndex_ = 0;
  }

  // --- extensions
  ownedNames_.clear();
  names_.assign(in.ppEnabledExtensionNames, in.ppEnabledExtensionNames + in.enabledExtensionCount);
  auto requested = [&](const char* n) {
    for (auto* e : names_)
      if (std::strcmp(e, n) == 0) return true;
    return false;
  };
  ownedNames_.reserve(4);
  auto add = [&](const char* n) {
    if (!requested(n) && hasExt(caps.extensions, n)) {
      ownedNames_.emplace_back(n);
      names_.push_back(ownedNames_.back().c_str());
    }
  };
  add(VK_NV_OPTICAL_FLOW_EXTENSION_NAME);
  add(VK_KHR_FORMAT_FEATURE_FLAGS_2_EXTENSION_NAME);
  add(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
  add(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);

  // --- features (widen existing requests in place, else prepend our structs)
  ci_ = in;
  const void* head = in.pNext;
  if (auto* f = findInChain(in.pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV)) {
    reinterpret_cast<VkPhysicalDeviceOpticalFlowFeaturesNV*>(f)->opticalFlow = VK_TRUE;
  } else {
    of_ = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV};
    of_.opticalFlow = VK_TRUE;
    of_.pNext = const_cast<void*>(head);
    head = &of_;
  }
  if (auto* f = findInChain(in.pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)) {
    reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(f)->timelineSemaphore = VK_TRUE;
  } else if (auto* g = findInChain(in.pNext,
                                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES)) {
    reinterpret_cast<VkPhysicalDeviceTimelineSemaphoreFeatures*>(g)->timelineSemaphore = VK_TRUE;
  } else {
    timeline_ = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
    timeline_.timelineSemaphore = VK_TRUE;
    timeline_.pNext = const_cast<void*>(head);
    head = &timeline_;
  }
  // The synchronization2 *feature* is deliberately not enabled: VK_NV_optical_flow
  // only depends on the VK_KHR_synchronization2 extension (added above / core in
  // 1.3), and the provider records no sync2 commands. Enabling it changed the
  // validation layer's layout tracking for the whole device (VVL skips barriers
  // with oldLayout == newLayout when synchronization2 is on, including foreign
  // queue-family acquires: gamescope's imported client images then report
  // UNASSIGNED-CoreValidation-DrawState-InvalidImageLayout every frame).
  ci_.pNext = head;
  ci_.queueCreateInfoCount = static_cast<uint32_t>(queues_.size());
  ci_.pQueueCreateInfos = queues_.data();
  ci_.enabledExtensionCount = static_cast<uint32_t>(names_.size());
  ci_.ppEnabledExtensionNames = names_.data();
  ofFamily_ = fam;
  modified_ = true;
  ofEnabled_ = true;
  return &ci_;
}

const VkDeviceCreateInfo* DeviceCreatePatch::apply(VkInstance instance,
                                                   PFN_vkGetInstanceProcAddr gipa,
                                                   VkPhysicalDevice phys,
                                                   const VkDeviceCreateInfo& in, bool want) {
  modified_ = ofEnabled_ = false;
  if (!want || !gipa) return &in;
  auto enumExt = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
      gipa(instance, "vkEnumerateDeviceExtensionProperties"));
  auto qfp = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
      gipa(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
  auto props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
      gipa(instance, "vkGetPhysicalDeviceProperties"));
  auto feats2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
      gipa(instance, "vkGetPhysicalDeviceFeatures2"));
  if (!feats2)
    feats2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        gipa(instance, "vkGetPhysicalDeviceFeatures2KHR"));
  if (!enumExt || !qfp || !props || !feats2) return &in;

  DeviceCaps caps;
  uint32_t n = 0;
  enumExt(phys, nullptr, &n, nullptr);
  std::vector<VkExtensionProperties> ext(n);
  enumExt(phys, nullptr, &n, ext.data());
  for (uint32_t i = 0; i < n; ++i) caps.extensions.emplace_back(ext[i].extensionName);
  if (!hasExt(caps.extensions, VK_NV_OPTICAL_FLOW_EXTENSION_NAME)) return &in;

  n = 0;
  qfp(phys, &n, nullptr);
  caps.queueFamilies.resize(n);
  qfp(phys, &n, caps.queueFamilies.data());

  VkPhysicalDeviceProperties p{};
  props(phys, &p);
  caps.apiVersion = p.apiVersion;

  VkPhysicalDeviceOpticalFlowFeaturesNV off{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV};
  VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  f2.pNext = &off;
  feats2(phys, &f2);
  caps.opticalFlowFeature = off.opticalFlow == VK_TRUE;
  return applyWith(in, caps);
}

}  // namespace refrakt::motion
