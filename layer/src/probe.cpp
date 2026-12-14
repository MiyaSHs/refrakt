// SPDX-License-Identifier: MIT-0
// Latency probe, see probe.h. Bench-only; never active unless REFRAKT_PROBE_OUT is set.
#include "probe.h"

#include "layer.h"

#include <refrakt/log.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <time.h>
#include <unordered_map>
#include <vector>

namespace refrakt::layer::probe {
namespace {

constexpr uint32_t kBlocks = 33;  // marker + 32 id bits (latency_app.cpp)
constexpr uint32_t kSlots = 8;

uint64_t nowNs() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

struct Out {
  std::mutex mtx;
  FILE* f = nullptr;
  uint32_t lines = 0;
  void line(const char* s) {
    std::lock_guard lk(mtx);
    if (!f) return;
    std::fputs(s, f);
    if (++lines % 64 == 0) std::fflush(f);
  }
  ~Out() {
    if (f) std::fclose(f);
  }
};

Out& out() {
  static Out o;
  static std::once_flag once;
  std::call_once(once, [] {
    if (const char* p = std::getenv("REFRAKT_PROBE_OUT"); p && *p) {
      o.f = std::fopen(p, "w");
      if (o.f) std::fputs("kind,a,b,c,d,e\n", o.f);
    }
  });
  return o;
}

uint32_t bytesPerPixel(VkFormat f) {
  switch (f) {
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R16G16B16A16_UNORM: return 8;
    default: return 4;
  }
}

// 1 = white block, 0 = black, from the first texel channel.
bool isWhite(VkFormat f, const uint8_t* px) {
  switch (f) {
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32: {
      uint32_t v;
      std::memcpy(&v, px, 4);
      return (v & 0x3ffu) > 511u;
    }
    case VK_FORMAT_R16G16B16A16_SFLOAT: {
      uint16_t h;
      std::memcpy(&h, px, 2);
      return (h & 0x7fffu) > 0x3800u;  // > 0.5
    }
    case VK_FORMAT_R16G16B16A16_UNORM: {
      uint16_t h;
      std::memcpy(&h, px, 2);
      return h > 0x7fffu;
    }
    default: return px[0] > 127 || px[1] > 127;
  }
}

struct Slot {
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  void* map = nullptr;
  VkFence fence = VK_NULL_HANDLE;
  VkSemaphore sem = VK_NULL_HANDLE;
  bool busy = false;
  uint64_t seq = 0, tPresent = 0, presentId = 0;
};

struct Sc {
  DeviceData* dd = nullptr;
  std::vector<VkImage> images;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent2D extent{};
  uint32_t family = UINT32_MAX;
  VkCommandPool pool = VK_NULL_HANDLE;
  Slot slots[kSlots];
  uint32_t next = 0;
  uint64_t seq = 0;
  bool failed = false;
  std::mutex mtx;

  ~Sc() {
    auto& v = dd->vk;
    for (auto& s : slots) {
      if (s.busy) v.WaitForFences(dd->device, 1, &s.fence, VK_TRUE, 100'000'000ull);
      if (s.busy) emit(s);
      if (s.fence) v.DestroyFence(dd->device, s.fence, nullptr);
      if (s.sem) v.DestroySemaphore(dd->device, s.sem, nullptr);
      if (s.buf) v.DestroyBuffer(dd->device, s.buf, nullptr);
      if (s.mem) v.FreeMemory(dd->device, s.mem, nullptr);
    }
    if (pool) v.DestroyCommandPool(dd->device, pool, nullptr);
  }

  void emit(Slot& s) {
    const uint32_t bpp = bytesPerPixel(format);
    auto* p = static_cast<const uint8_t*>(s.map);
    long long id = -1;
    if (isWhite(format, p)) {
      uint32_t v = 0;
      for (uint32_t b = 1; b < kBlocks; ++b) v = (v << 1) | (isWhite(format, p + b * bpp) ? 1u : 0u);
      id = v;
    }
    uint32_t raw0;
    std::memcpy(&raw0, p, 4);
    char line[160];
    std::snprintf(line, sizeof line, "P,%llu,%llu,%llu,%lld,%08x\n", (unsigned long long)s.seq,
                  (unsigned long long)s.tPresent, (unsigned long long)s.presentId, id, raw0);
    out().line(line);
    s.busy = false;
  }

  bool setup(uint32_t fam) {
    auto& v = dd->vk;
    family = fam;
    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp.queueFamilyIndex = fam;
    if (v.CreateCommandPool(dd->device, &cp, nullptr, &pool) != VK_SUCCESS) return false;
    VkPhysicalDeviceMemoryProperties mp{};
    v.GetPhysicalDeviceMemoryProperties(dd->phys, &mp);
    for (auto& s : slots) {
      VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
      ai.commandPool = pool;
      ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      ai.commandBufferCount = 1;
      if (v.AllocateCommandBuffers(dd->device, &ai, &s.cmd) != VK_SUCCESS) return false;
      // Command buffers are dispatchable: install the loader dispatch pointer.
      if (dd->setLoaderData) dd->setLoaderData(dd->device, s.cmd);
      VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
      bi.size = kBlocks * 8;
      bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      if (v.CreateBuffer(dd->device, &bi, nullptr, &s.buf) != VK_SUCCESS) return false;
      VkMemoryRequirements mr;
      v.GetBufferMemoryRequirements(dd->device, s.buf, &mr);
      uint32_t type = UINT32_MAX;
      const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) {
          type = i;
          break;
        }
      if (type == UINT32_MAX) return false;
      VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
      ma.allocationSize = mr.size;
      ma.memoryTypeIndex = type;
      if (v.AllocateMemory(dd->device, &ma, nullptr, &s.mem) != VK_SUCCESS) return false;
      v.BindBufferMemory(dd->device, s.buf, s.mem, 0);
      if (v.MapMemory(dd->device, s.mem, 0, VK_WHOLE_SIZE, 0, &s.map) != VK_SUCCESS) return false;
      VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
      if (v.CreateFence(dd->device, &fi, nullptr, &s.fence) != VK_SUCCESS) return false;
      VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
      if (v.CreateSemaphore(dd->device, &si, nullptr, &s.sem) != VK_SUCCESS) return false;
    }
    return true;
  }

  void drain() {
    for (auto& s : slots)
      if (s.busy && dd->vk.GetFenceStatus(dd->device, s.fence) == VK_SUCCESS) {
        dd->vk.ResetFences(dd->device, 1, &s.fence);
        emit(s);
      }
  }
};

std::mutex g_mtx;
std::unordered_map<VkSwapchainKHR, std::shared_ptr<Sc>> g_sc;

uint64_t presentIdOf(const VkPresentInfoKHR* info) {
  for (auto* p = static_cast<const VkBaseInStructure*>(info->pNext); p; p = p->pNext)
    if (p->sType == VK_STRUCTURE_TYPE_PRESENT_ID_KHR) {
      auto* pid = reinterpret_cast<const VkPresentIdKHR*>(p);
      return pid->swapchainCount && pid->pPresentIds ? pid->pPresentIds[0] : 0;
    }
  return 0;
}

}  // namespace

bool enabled() {
  static const bool on = [] {
    const char* p = std::getenv("REFRAKT_PROBE_OUT");
    return p && *p;
  }();
  return on;
}

const VkSwapchainCreateInfoKHR* patchSwapchainInfo(const VkSwapchainCreateInfoKHR* ci,
                                                   VkSwapchainCreateInfoKHR* storage) {
  if (!enabled()) return ci;
  *storage = *ci;
  storage->imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  // Experiment knob: override the caller's (gamescope's) present mode.
  if (const char* m = std::getenv("REFRAKT_PROBE_PRESENT_MODE")) {
    if (!std::strcmp(m, "mailbox")) storage->presentMode = VK_PRESENT_MODE_MAILBOX_KHR;
    else if (!std::strcmp(m, "immediate")) storage->presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
    else if (!std::strcmp(m, "fifo_relaxed")) storage->presentMode = VK_PRESENT_MODE_FIFO_RELAXED_KHR;
    refrakt::log(Level::Info, "probe: present mode %d -> %d", int(ci->presentMode), int(storage->presentMode));
  }
  return storage;
}

void onSwapchainCreated(DeviceData* dd, const VkSwapchainCreateInfoKHR* ci, VkSwapchainKHR sc) {
  if (!enabled() || !dd->vk.GetSwapchainImagesKHR) return;
  auto s = std::make_shared<Sc>();
  s->dd = dd;
  s->format = ci->imageFormat;
  s->extent = ci->imageExtent;
  uint32_t n = 0;
  dd->vk.GetSwapchainImagesKHR(dd->device, sc, &n, nullptr);
  s->images.resize(n);
  dd->vk.GetSwapchainImagesKHR(dd->device, sc, &n, s->images.data());
  refrakt::log(Level::Info, "probe: swapchain %ux%u format %d, %u images", ci->imageExtent.width,
               ci->imageExtent.height, int(ci->imageFormat), n);
  std::lock_guard lk(g_mtx);
  g_sc[sc] = std::move(s);
}

void onSwapchainDestroyed(DeviceData*, VkSwapchainKHR sc) {
  if (!enabled()) return;
  std::shared_ptr<Sc> s;
  {
    std::lock_guard lk(g_mtx);
    auto it = g_sc.find(sc);
    if (it == g_sc.end()) return;
    s = std::move(it->second);
    g_sc.erase(it);
  }
  std::lock_guard lk(out().mtx);
  if (out().f) std::fflush(out().f);
}

void noteWaitForPresent(uint64_t presentId, VkResult r) {
  const uint64_t t = nowNs();
  char line[96];
  std::snprintf(line, sizeof line, "W,%llu,%llu,%d,,\n", (unsigned long long)presentId,
                (unsigned long long)t, int(r));
  out().line(line);
  // Experiment knob (simulates a gamescope vblank-phase patch without
  // rebuilding gamescope): gamescope timestamps "vblank" when this returns, so
  // returning (refresh - shift) later moves its wakeup phase `shift` earlier.
  static const long shiftUs = [] {
    const char* e = std::getenv("REFRAKT_PROBE_VBLANK_SHIFT_US");
    return e ? std::atol(e) : 0L;
  }();
  static const long refreshUs = [] {
    const char* e = std::getenv("REFRAKT_PROBE_REFRESH_US");
    return e ? std::atol(e) : 16667L;
  }();
  if (shiftUs > 0 && shiftUs < refreshUs && r == VK_SUCCESS) {
    const uint64_t until = t + uint64_t(refreshUs - shiftUs) * 1000ull;
    timespec ts{time_t(until / 1000000000ull), long(until % 1000000000ull)};
    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
  }
}

VkResult present(DeviceData* dd, VkQueue queue, const VkPresentInfoKHR* info,
                 const std::function<VkResult(const VkPresentInfoKHR*)>& next) {
  const uint64_t t = nowNs();
  if (info->swapchainCount != 1) return next(info);
  std::shared_ptr<Sc> s;
  {
    std::lock_guard lk(g_mtx);
    auto it = g_sc.find(info->pSwapchains[0]);
    if (it != g_sc.end()) s = it->second;
  }
  uint32_t family = UINT32_MAX;
  {
    std::lock_guard lk(dd->mtx);
    auto it = dd->queueFamily.find(queue);
    if (it != dd->queueFamily.end()) family = it->second;
  }
  if (!s || family == UINT32_MAX) return next(info);
  std::lock_guard lk(s->mtx);
  if (s->failed) return next(info);
  if (s->pool == VK_NULL_HANDLE && !s->setup(family)) {
    refrakt::log(Level::Warn, "probe: setup failed; probe off for this swapchain");
    s->failed = true;
    return next(info);
  }
  s->drain();
  Slot& sl = s->slots[s->next];
  if (sl.busy) {  // oldest still in flight: wait briefly
    if (dd->vk.WaitForFences(dd->device, 1, &sl.fence, VK_TRUE, 50'000'000ull) != VK_SUCCESS)
      return next(info);
    dd->vk.ResetFences(dd->device, 1, &sl.fence);
    s->emit(sl);
  }
  const uint32_t idx = info->pImageIndices[0];
  if (idx >= s->images.size()) return next(info);
  s->next = (s->next + 1) % kSlots;

  auto& v = dd->vk;
  v.ResetCommandBuffer(sl.cmd, 0);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  v.BeginCommandBuffer(sl.cmd, &bi);
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  b.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
  b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = s->images[idx];
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  v.CmdPipelineBarrier(sl.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                       nullptr, 0, nullptr, 1, &b);
  static const uint32_t block = [] {
    const char* e = std::getenv("REFRAKT_PROBE_BLOCK");
    return e ? uint32_t(std::atoi(e)) : 24u;
  }();
  static const uint32_t srcW = [] {
    const char* e = std::getenv("REFRAKT_PROBE_SRC_W");
    return e ? uint32_t(std::atoi(e)) : 0u;
  }();
  const double scale = srcW ? double(s->extent.width) / srcW : 1.0;
  const uint32_t bpp = bytesPerPixel(s->format);
  VkBufferImageCopy r[kBlocks]{};
  for (uint32_t i = 0; i < kBlocks; ++i) {
    r[i].bufferOffset = VkDeviceSize(i) * bpp;
    r[i].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    uint32_t x = uint32_t((i * block + block / 2) * scale), y = uint32_t((block / 2) * scale);
    r[i].imageOffset = {int32_t(std::min(x, s->extent.width - 1)), int32_t(std::min(y, s->extent.height - 1)), 0};
    r[i].imageExtent = {1, 1, 1};
  }
  v.CmdCopyImageToBuffer(sl.cmd, s->images[idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sl.buf, kBlocks, r);
  std::swap(b.oldLayout, b.newLayout);
  b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  b.dstAccessMask = 0;
  v.CmdPipelineBarrier(sl.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0,
                       nullptr, 0, nullptr, 1, &b);
  VkBufferMemoryBarrier hb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  hb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  hb.srcQueueFamilyIndex = hb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  hb.buffer = sl.buf;
  hb.size = VK_WHOLE_SIZE;
  v.CmdPipelineBarrier(sl.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
                       &hb, 0, nullptr);
  v.EndCommandBuffer(sl.cmd);

  thread_local std::vector<VkPipelineStageFlags> stages;
  stages.assign(info->waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.waitSemaphoreCount = info->waitSemaphoreCount;
  si.pWaitSemaphores = info->pWaitSemaphores;
  si.pWaitDstStageMask = stages.data();
  si.commandBufferCount = 1;
  si.pCommandBuffers = &sl.cmd;
  si.signalSemaphoreCount = 1;
  si.pSignalSemaphores = &sl.sem;
  if (v.QueueSubmit(queue, 1, &si, sl.fence) != VK_SUCCESS) {
    s->failed = true;
    return next(info);
  }
  sl.busy = true;
  sl.seq = s->seq++;
  sl.tPresent = t;
  sl.presentId = presentIdOf(info);
  VkPresentInfoKHR pi = *info;
  pi.waitSemaphoreCount = 1;
  pi.pWaitSemaphores = &sl.sem;
  return next(&pi);
}

}  // namespace refrakt::layer::probe
