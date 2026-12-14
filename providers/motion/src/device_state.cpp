// SPDX-License-Identifier: MIT-0
#include "device_state.h"

#include <string>
#include <unordered_map>

#include "motion_log.h"

namespace refrakt::motion {
namespace {

std::mutex g_mutex;
std::unordered_map<VkDevice, std::shared_ptr<DeviceState>> g_devices;

// beginFrame(): per recording thread (the layer records and submits a present on
// one thread; providers run inside that recording).
thread_local VkDevice t_splitDevice = VK_NULL_HANDLE;
thread_local bool t_split = false;

VkResult submitJob(DeviceState& ds, OfJob& j) {
  VkTimelineSemaphoreSubmitInfo tl{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
  tl.waitSemaphoreValueCount = 1;
  tl.pWaitSemaphoreValues = &j.waitValue;
  tl.signalSemaphoreValueCount = 1;
  tl.pSignalSemaphoreValues = &j.signalValue;
  VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.pNext = &tl;
  si.waitSemaphoreCount = 1;
  si.pWaitSemaphores = &j.waitMain;
  si.pWaitDstStageMask = &stage;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &j.cmd;
  si.signalSemaphoreCount = 1;
  si.pSignalSemaphores = &j.signalOf;
  std::lock_guard qlk(ds.ofQueueMutex);
  return ds.fn.QueueSubmit(ds.ofQueue, 1, &si, VK_NULL_HANDLE);
}

}  // namespace

bool Fns::load(VkDevice dev, PFN_vkGetDeviceProcAddr gdpa) {
  bool ok = true;
#define X(n)                                                     \
  n = reinterpret_cast<PFN_vk##n>(gdpa(dev, "vk" #n));           \
  if (!n) ok = false;
  REFRAKT_MOTION_DEVICE_FNS(X)
#undef X
#define X(n)                                                     \
  n = reinterpret_cast<PFN_vk##n>(gdpa(dev, "vk" #n));           \
  if (!n) n = reinterpret_cast<PFN_vk##n>(gdpa(dev, "vk" #n "KHR"));
  REFRAKT_MOTION_DEVICE_FNS_OPT(X)
#undef X
  return ok;
}

int32_t DeviceState::findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags want) const {
  for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
    if ((typeBits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & want) == want)
      return static_cast<int32_t>(i);
  for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
    if (typeBits & (1u << i)) return static_cast<int32_t>(i);
  return -1;
}

std::shared_ptr<DeviceState> deviceState(VkDevice dev) {
  std::lock_guard lk(g_mutex);
  auto it = g_devices.find(dev);
  return it == g_devices.end() ? nullptr : it->second;
}

void registerSync(DeviceState& ds, ProviderSync* s) {
  std::lock_guard lk(ds.mutex);
  ds.syncs.push_back(s);
}

void unregisterSync(DeviceState& ds, ProviderSync* s) {
  std::lock_guard lk(ds.mutex);
  std::erase(ds.syncs, s);
}

void beginFrame(VkDevice device, bool split) {
  t_splitDevice = device;
  t_split = split;
}

bool splitAvailable(VkDevice dev) { return t_split && t_splitDevice == dev; }

void onDeviceCreated(VkDevice device, VkPhysicalDevice phys, VkInstance instance,
                     PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa,
                     PFN_vkSetDeviceLoaderData setLoaderData, const DeviceCreatePatch* patch) {
  if (!device || !gdpa || !gipa) return;
  auto ds = std::make_shared<DeviceState>();
  ds->device = device;
  ds->phys = phys;
  ds->setLoaderData = setLoaderData;
  if (!ds->fn.load(device, gdpa)) {
    MLOG_WARN("motion: missing device entry points, provider disabled");
    return;
  }
  auto memProps = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
      gipa(instance, "vkGetPhysicalDeviceMemoryProperties"));
  if (!memProps) return;
  memProps(phys, &ds->memProps);

  // Timestamps (GPU cost logging of the NVOF hand-off); optional.
  auto props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
      gipa(instance, "vkGetPhysicalDeviceProperties"));
  auto qfp = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
      gipa(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
  if (props && qfp && ds->fn.CreateQueryPool && ds->fn.DestroyQueryPool &&
      ds->fn.CmdResetQueryPool && ds->fn.CmdWriteTimestamp && ds->fn.GetQueryPoolResults) {
    VkPhysicalDeviceProperties pp{};
    props(phys, &pp);
    ds->timestampPeriodNs = pp.limits.timestampPeriod;
    uint32_t n = 0;
    qfp(phys, &n, nullptr);
    std::vector<VkQueueFamilyProperties> fams(n);
    qfp(phys, &n, fams.data());
    for (auto& f : fams) ds->timestampBits.push_back(f.timestampValidBits);
  }

  const Fns& f = ds->fn;
  bool of = patch && patch->opticalFlowEnabled() && f.CreateOpticalFlowSessionNV &&
            f.DestroyOpticalFlowSessionNV && f.BindOpticalFlowSessionImageNV &&
            f.CmdOpticalFlowExecuteNV && f.GetSemaphoreCounterValue && f.WaitSemaphores;
  if (of) {
    auto props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        gipa(instance, "vkGetPhysicalDeviceProperties2"));
    auto ofFormats = reinterpret_cast<PFN_vkGetPhysicalDeviceOpticalFlowImageFormatsNV>(
        gipa(instance, "vkGetPhysicalDeviceOpticalFlowImageFormatsNV"));
    if (props2 && ofFormats) {
      ds->ofProps = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_PROPERTIES_NV};
      VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
      p2.pNext = &ds->ofProps;
      props2(phys, &p2);
      auto supports = [&](VkOpticalFlowUsageFlagsNV usage, VkFormat want) {
        VkOpticalFlowImageFormatInfoNV info{VK_STRUCTURE_TYPE_OPTICAL_FLOW_IMAGE_FORMAT_INFO_NV};
        info.usage = usage;
        uint32_t n = 0;
        if (ofFormats(phys, &info, &n, nullptr) != VK_SUCCESS || n == 0) return false;
        std::vector<VkOpticalFlowImageFormatPropertiesNV> v(
            n, {VK_STRUCTURE_TYPE_OPTICAL_FLOW_IMAGE_FORMAT_PROPERTIES_NV});
        ofFormats(phys, &info, &n, v.data());
        for (auto& e : v)
          if (e.format == want) return true;
        return false;
      };
      ds->ofFormatsOk =
          supports(VK_OPTICAL_FLOW_USAGE_INPUT_BIT_NV, ds->ofInputFormat) &&
          supports(VK_OPTICAL_FLOW_USAGE_OUTPUT_BIT_NV, ds->ofFlowFormat) &&
          (ds->ofProps.supportedOutputGridSizes & VK_OPTICAL_FLOW_GRID_SIZE_4X4_BIT_NV);
      if (ds->ofProps.costSupported) {
        for (VkFormat c : {VK_FORMAT_R8_UINT, VK_FORMAT_R32_UINT})
          if (supports(VK_OPTICAL_FLOW_USAGE_COST_BIT_NV, c)) {
            ds->ofCostFormat = c;
            break;
          }
      }
    }
    if (ds->ofFormatsOk) {
      f.GetDeviceQueue(device, patch->ofQueueFamily(), patch->ofQueueIndex(), &ds->ofQueue);
      if (ds->ofQueue && setLoaderData) setLoaderData(device, ds->ofQueue);
      ds->ofFamily = patch->ofQueueFamily();
      ds->ofEnabled = ds->ofQueue != VK_NULL_HANDLE;
    }
  }
  if (ds->ofEnabled)
    MLOG_INFO("motion: device ready, NVIDIA optical flow enabled (grids 0x%x, cost %s, "
              "hints %s, OF-queue timestamps %s)",
              ds->ofProps.supportedOutputGridSizes, ds->ofCostFormat ? "yes" : "no",
              ds->ofProps.hintSupported ? "yes" : "no",
              ds->timestamps(ds->ofFamily) ? "yes" : "no");
  else
    MLOG_INFO("motion: device ready, NVIDIA optical flow unavailable (compute fallback)");
  std::lock_guard lk(g_mutex);
  g_devices[device] = std::move(ds);
}

void onDeviceDestroyed(VkDevice device) {
  std::lock_guard lk(g_mutex);
  g_devices.erase(device);
}

void collectSubmitSync(VkDevice device, SubmitSync& out) {
  auto ds = deviceState(device);
  if (!ds) return;
  std::lock_guard lk(ds->mutex);
  for (ProviderSync* s : ds->syncs) {
    if (!s->recorded) continue;  // provider of another swapchain, not part of this submit
    if (s->waitSem) {
      out.waitSemaphores.push_back(s->waitSem);
      out.waitValues.push_back(s->waitValue);
      out.waitStages.push_back(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                               VK_PIPELINE_STAGE_TRANSFER_BIT);
    }
    if (s->signalSem) {
      out.signalSemaphores.push_back(s->signalSem);
      out.signalValues.push_back(s->signalValue);
    }
    if (s->preCmd) {
      out.preCommandBuffers.push_back(s->preCmd);
      if (s->preWaitSem) {
        out.preWaitSemaphores.push_back(s->preWaitSem);
        out.preWaitValues.push_back(s->preWaitValue);
        out.preWaitStages.push_back(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      }
      if (s->preSignalSem) {
        out.preSignalSemaphores.push_back(s->preSignalSem);
        out.preSignalValues.push_back(s->preSignalValue);
      }
    }
    s->collected = true;
  }
}

void afterPreSubmit(VkDevice device, bool submitted, SubmitSync& out) {
  auto ds = deviceState(device);
  if (!ds) return;
  std::lock_guard lk(ds->mutex);
  for (ProviderSync* s : ds->syncs) {
    if (!s->collected || !s->preCmd) continue;
    s->preSubmitted = submitted;
    if (!s->hasJob || !s->sameFrameJob || !submitted) continue;
    VkResult r = submitJob(*ds, s->job);
    s->hasJob = false;
    s->jobOk = r == VK_SUCCESS;
    if (r != VK_SUCCESS) {
      MLOG_WARN("motion: same-frame optical flow submit failed (%d)", static_cast<int>(r));
      continue;
    }
    out.waitSemaphores.push_back(s->job.signalOf);
    out.waitValues.push_back(s->job.signalValue);
    out.waitStages.push_back(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
  }
}

void afterSubmit(VkDevice device, bool submitted) {
  auto ds = deviceState(device);
  if (!ds) return;
  std::lock_guard lk(ds->mutex);
  for (ProviderSync* s : ds->syncs) {
    if (!s->collected) continue;
    s->recorded = false;
    s->submitted = submitted;
    if (!s->hasJob || s->sameFrameJob || !submitted) continue;
    VkResult r = submitJob(*ds, s->job);
    s->hasJob = false;
    s->jobOk = r == VK_SUCCESS;
    if (r != VK_SUCCESS) MLOG_WARN("motion: optical flow submit failed (%d)", static_cast<int>(r));
  }
}

bool queryStatus(VkDevice device, MotionStatus& out) {
  auto ds = deviceState(device);
  if (!ds) return false;
  std::lock_guard lk(ds->mutex);
  if (!ds->haveStatus) return false;
  out = ds->status;
  return true;
}

}  // namespace refrakt::motion
