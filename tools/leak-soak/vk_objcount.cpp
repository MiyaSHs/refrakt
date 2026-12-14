// SPDX-License-Identifier: MIT-0
// VK_LAYER_REFRAKT_objcount: a tiny explicit Vulkan layer for leak soaks. It
// counts live Vulkan objects of the process (images, buffers, views, device
// memory + bytes, semaphores, fences, events, pools, pipelines, layouts,
// samplers, query pools, optical-flow sessions, swapchains) and exported memory
// fds, and appends one CSV line per second to $REFRAKT_OBJCOUNT_FILE ("%p" =
// pid) while the counts change (and every 10 s otherwise).
//
// Enable it BELOW the refrakt layer, so it sees the layer's own calls:
// refrakt is an implicit layer, explicit layers from VK_INSTANCE_LAYERS go
// under implicit ones:
//   VK_LAYER_PATH=<dir with VkLayer_refrakt_objcount.json> \
//   VK_INSTANCE_LAYERS=VK_LAYER_REFRAKT_objcount REFRAKT_OBJCOUNT_FILE=/tmp/x-%p.csv app
// In gamescope hook mode it sees gamescope's and the hook's objects together.
// Build: tools/leak-soak/build_objcount.sh OUT_DIR
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#define OC_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

enum Kind {
  kImage, kBuffer, kImageView, kBufferView, kMemory, kSemaphore, kFence, kEvent, kCommandPool,
  kDescriptorPool, kPipeline, kPipelineLayout, kSetLayout, kShaderModule, kSampler, kQueryPool,
  kPipelineCache, kOfSession, kSwapchain, kRenderPass, kFramebuffer, kKinds
};
const char* kNames[kKinds] = {"images",   "buffers",   "image_views", "buffer_views", "memory",
                              "semaphores", "fences",  "events",      "cmd_pools",    "desc_pools",
                              "pipelines", "pipe_layouts", "set_layouts", "shader_modules", "samplers",
                              "query_pools", "pipe_caches", "of_sessions", "swapchains", "render_passes",
                              "framebuffers"};

std::mutex g_mtx;
std::unordered_map<uint64_t, VkDeviceSize> g_live[kKinds];  // handle -> bytes (memory) or 0
uint64_t g_memBytes = 0, g_exportedFds = 0, g_devices = 0;
std::atomic<bool> g_writerStarted{false};

void add(Kind k, uint64_t h, VkDeviceSize bytes = 0) {
  if (!h) return;
  std::lock_guard lk(g_mtx);
  g_live[k][h] = bytes;
  g_memBytes += bytes;
}
void del(Kind k, uint64_t h) {
  if (!h) return;
  std::lock_guard lk(g_mtx);
  auto it = g_live[k].find(h);
  if (it == g_live[k].end()) return;
  g_memBytes -= it->second;
  g_live[k].erase(it);
}

void writer() {
  const char* p = std::getenv("REFRAKT_OBJCOUNT_FILE");
  if (!p || !*p) return;
  std::string path = p;
  if (auto i = path.find("%p"); i != std::string::npos) path.replace(i, 2, std::to_string(getpid()));
  FILE* f = std::fopen(path.c_str(), "a");
  if (!f) return;
  std::fprintf(f, "t,pid,devices,mem_mb,exported_fds");
  for (const char* n : kNames) std::fprintf(f, ",%s", n);
  std::fprintf(f, "\n");
  std::fflush(f);
  const auto t0 = std::chrono::steady_clock::now();
  std::string last;
  int idle = 0;
  for (;;) {
    std::string line;
    {
      std::lock_guard lk(g_mtx);
      char b[128];
      std::snprintf(b, sizeof b, ",%d,%llu,%.2f,%llu", int(getpid()), (unsigned long long)g_devices,
                    double(g_memBytes) / (1024.0 * 1024.0), (unsigned long long)g_exportedFds);
      line = b;
      for (auto& m : g_live) line += "," + std::to_string(m.size());
    }
    if (line != last || ++idle >= 10) {
      const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(f, "%.1f%s\n", t, line.c_str());
      std::fflush(f);
      last = line;
      idle = 0;
    }
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
}

template <typename T>
uint64_t h64(T h) {
  return (uint64_t)h;
}

void* key(void* dispatchable) { return *reinterpret_cast<void**>(dispatchable); }

struct InstanceFns {
  PFN_vkGetInstanceProcAddr gipa = nullptr;
  PFN_vkDestroyInstance DestroyInstance = nullptr;
};
struct DeviceFns {
  PFN_vkGetDeviceProcAddr gdpa = nullptr;
  PFN_vkDestroyDevice DestroyDevice = nullptr;
#define OC_FN(n) PFN_vk##n n = nullptr;
#define OC_FNS(X)                                                                                         \
  X(CreateImage) X(DestroyImage) X(CreateBuffer) X(DestroyBuffer) X(CreateImageView) X(DestroyImageView) \
  X(CreateBufferView) X(DestroyBufferView) X(AllocateMemory) X(FreeMemory) X(CreateSemaphore)           \
  X(DestroySemaphore) X(CreateFence) X(DestroyFence) X(CreateEvent) X(DestroyEvent) X(CreateCommandPool) \
  X(DestroyCommandPool) X(CreateDescriptorPool) X(DestroyDescriptorPool) X(CreateComputePipelines)       \
  X(CreateGraphicsPipelines) X(DestroyPipeline) X(CreatePipelineLayout) X(DestroyPipelineLayout)         \
  X(CreateDescriptorSetLayout) X(DestroyDescriptorSetLayout) X(CreateShaderModule) X(DestroyShaderModule) \
  X(CreateSampler) X(DestroySampler) X(CreateQueryPool) X(DestroyQueryPool) X(CreatePipelineCache)       \
  X(DestroyPipelineCache) X(CreateOpticalFlowSessionNV) X(DestroyOpticalFlowSessionNV)                   \
  X(CreateSwapchainKHR) X(DestroySwapchainKHR) X(GetMemoryFdKHR) X(CreateRenderPass) X(CreateRenderPass2) \
  X(DestroyRenderPass) X(CreateFramebuffer) X(DestroyFramebuffer)
  OC_FNS(OC_FN)
};

std::mutex g_mapMtx;
std::unordered_map<void*, InstanceFns> g_inst;
std::unordered_map<void*, DeviceFns> g_dev;

DeviceFns* dev(VkDevice d) {
  std::lock_guard lk(g_mapMtx);
  auto it = g_dev.find(key(d));
  return it == g_dev.end() ? nullptr : &it->second;  // node-based map: stable address
}

// ---- tracked calls --------------------------------------------------------
#define OC_PAIR(CreateN, DestroyN, Type, Info, K)                                                          \
  VKAPI_ATTR VkResult VKAPI_CALL CreateN(VkDevice d, const Info* ci, const VkAllocationCallbacks* a,      \
                                         Type* out) {                                                     \
    VkResult r = dev(d)->CreateN(d, ci, a, out);                                                          \
    if (r == VK_SUCCESS) add(K, h64(*out));                                                               \
    return r;                                                                                             \
  }                                                                                                       \
  VKAPI_ATTR void VKAPI_CALL DestroyN(VkDevice d, Type h, const VkAllocationCallbacks* a) {               \
    del(K, h64(h));                                                                                       \
    dev(d)->DestroyN(d, h, a);                                                                            \
  }

OC_PAIR(CreateImage, DestroyImage, VkImage, VkImageCreateInfo, kImage)
OC_PAIR(CreateBuffer, DestroyBuffer, VkBuffer, VkBufferCreateInfo, kBuffer)
OC_PAIR(CreateImageView, DestroyImageView, VkImageView, VkImageViewCreateInfo, kImageView)
OC_PAIR(CreateBufferView, DestroyBufferView, VkBufferView, VkBufferViewCreateInfo, kBufferView)
OC_PAIR(CreateSemaphore, DestroySemaphore, VkSemaphore, VkSemaphoreCreateInfo, kSemaphore)
OC_PAIR(CreateFence, DestroyFence, VkFence, VkFenceCreateInfo, kFence)
OC_PAIR(CreateEvent, DestroyEvent, VkEvent, VkEventCreateInfo, kEvent)
OC_PAIR(CreateCommandPool, DestroyCommandPool, VkCommandPool, VkCommandPoolCreateInfo, kCommandPool)
OC_PAIR(CreateDescriptorPool, DestroyDescriptorPool, VkDescriptorPool, VkDescriptorPoolCreateInfo, kDescriptorPool)
OC_PAIR(CreatePipelineLayout, DestroyPipelineLayout, VkPipelineLayout, VkPipelineLayoutCreateInfo, kPipelineLayout)
OC_PAIR(CreateDescriptorSetLayout, DestroyDescriptorSetLayout, VkDescriptorSetLayout, VkDescriptorSetLayoutCreateInfo,
        kSetLayout)
OC_PAIR(CreateShaderModule, DestroyShaderModule, VkShaderModule, VkShaderModuleCreateInfo, kShaderModule)
OC_PAIR(CreateSampler, DestroySampler, VkSampler, VkSamplerCreateInfo, kSampler)
OC_PAIR(CreateQueryPool, DestroyQueryPool, VkQueryPool, VkQueryPoolCreateInfo, kQueryPool)
OC_PAIR(CreatePipelineCache, DestroyPipelineCache, VkPipelineCache, VkPipelineCacheCreateInfo, kPipelineCache)
OC_PAIR(CreateOpticalFlowSessionNV, DestroyOpticalFlowSessionNV, VkOpticalFlowSessionNV,
        VkOpticalFlowSessionCreateInfoNV, kOfSession)
OC_PAIR(CreateSwapchainKHR, DestroySwapchainKHR, VkSwapchainKHR, VkSwapchainCreateInfoKHR, kSwapchain)
OC_PAIR(CreateRenderPass, DestroyRenderPass, VkRenderPass, VkRenderPassCreateInfo, kRenderPass)
OC_PAIR(CreateFramebuffer, DestroyFramebuffer, VkFramebuffer, VkFramebufferCreateInfo, kFramebuffer)

VKAPI_ATTR VkResult VKAPI_CALL CreateRenderPass2(VkDevice d, const VkRenderPassCreateInfo2* ci,
                                                 const VkAllocationCallbacks* a, VkRenderPass* out) {
  VkResult r = dev(d)->CreateRenderPass2(d, ci, a, out);
  if (r == VK_SUCCESS) add(kRenderPass, h64(*out));
  return r;
}

VKAPI_ATTR VkResult VKAPI_CALL AllocateMemory(VkDevice d, const VkMemoryAllocateInfo* ai,
                                              const VkAllocationCallbacks* a, VkDeviceMemory* out) {
  VkResult r = dev(d)->AllocateMemory(d, ai, a, out);
  if (r == VK_SUCCESS) add(kMemory, h64(*out), ai->allocationSize);
  return r;
}
VKAPI_ATTR void VKAPI_CALL FreeMemory(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks* a) {
  del(kMemory, h64(m));
  dev(d)->FreeMemory(d, m, a);
}
VKAPI_ATTR VkResult VKAPI_CALL CreateComputePipelines(VkDevice d, VkPipelineCache c, uint32_t n,
                                                      const VkComputePipelineCreateInfo* ci,
                                                      const VkAllocationCallbacks* a, VkPipeline* out) {
  VkResult r = dev(d)->CreateComputePipelines(d, c, n, ci, a, out);
  for (uint32_t i = 0; i < n; ++i) add(kPipeline, h64(out[i]));
  return r;
}
VKAPI_ATTR VkResult VKAPI_CALL CreateGraphicsPipelines(VkDevice d, VkPipelineCache c, uint32_t n,
                                                       const VkGraphicsPipelineCreateInfo* ci,
                                                       const VkAllocationCallbacks* a, VkPipeline* out) {
  VkResult r = dev(d)->CreateGraphicsPipelines(d, c, n, ci, a, out);
  for (uint32_t i = 0; i < n; ++i) add(kPipeline, h64(out[i]));
  return r;
}
VKAPI_ATTR void VKAPI_CALL DestroyPipeline(VkDevice d, VkPipeline p, const VkAllocationCallbacks* a) {
  del(kPipeline, h64(p));
  dev(d)->DestroyPipeline(d, p, a);
}
VKAPI_ATTR VkResult VKAPI_CALL GetMemoryFdKHR(VkDevice d, const VkMemoryGetFdInfoKHR* gi, int* fd) {
  VkResult r = dev(d)->GetMemoryFdKHR(d, gi, fd);
  if (r == VK_SUCCESS) {
    std::lock_guard lk(g_mtx);
    ++g_exportedFds;
  }
  return r;
}

// ---- instance / device ----------------------------------------------------
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice d, const char* name);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetInstanceProcAddr(VkInstance i, const char* name);

VKAPI_ATTR VkResult VKAPI_CALL CreateInstance(const VkInstanceCreateInfo* ci, const VkAllocationCallbacks* a,
                                              VkInstance* out) {
  auto* lci = (VkLayerInstanceCreateInfo*)ci->pNext;
  while (lci && !(lci->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && lci->function == VK_LAYER_LINK_INFO))
    lci = (VkLayerInstanceCreateInfo*)lci->pNext;
  if (!lci) return VK_ERROR_INITIALIZATION_FAILED;
  PFN_vkGetInstanceProcAddr gipa = lci->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  lci->u.pLayerInfo = lci->u.pLayerInfo->pNext;
  auto create = (PFN_vkCreateInstance)gipa(nullptr, "vkCreateInstance");
  VkResult r = create(ci, a, out);
  if (r != VK_SUCCESS) return r;
  InstanceFns f;
  f.gipa = gipa;
  f.DestroyInstance = (PFN_vkDestroyInstance)gipa(*out, "vkDestroyInstance");
  std::lock_guard lk(g_mapMtx);
  g_inst[key(*out)] = f;
  if (!g_writerStarted.exchange(true)) std::thread(writer).detach();
  return r;
}

VKAPI_ATTR void VKAPI_CALL DestroyInstance(VkInstance i, const VkAllocationCallbacks* a) {
  PFN_vkDestroyInstance d = nullptr;
  {
    std::lock_guard lk(g_mapMtx);
    auto it = g_inst.find(key(i));
    if (it == g_inst.end()) return;
    d = it->second.DestroyInstance;
    g_inst.erase(it);
  }
  d(i, a);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateDevice(VkPhysicalDevice phys, const VkDeviceCreateInfo* ci,
                                            const VkAllocationCallbacks* a, VkDevice* out) {
  auto* lci = (VkLayerDeviceCreateInfo*)ci->pNext;
  while (lci && !(lci->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && lci->function == VK_LAYER_LINK_INFO))
    lci = (VkLayerDeviceCreateInfo*)lci->pNext;
  if (!lci) return VK_ERROR_INITIALIZATION_FAILED;
  PFN_vkGetInstanceProcAddr gipa = lci->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  PFN_vkGetDeviceProcAddr gdpa = lci->u.pLayerInfo->pfnNextGetDeviceProcAddr;
  lci->u.pLayerInfo = lci->u.pLayerInfo->pNext;
  auto create = (PFN_vkCreateDevice)gipa(nullptr, "vkCreateDevice");
  VkResult r = create(phys, ci, a, out);
  if (r != VK_SUCCESS) return r;
  DeviceFns f;
  f.gdpa = gdpa;
  f.DestroyDevice = (PFN_vkDestroyDevice)gdpa(*out, "vkDestroyDevice");
#define OC_LOAD(n) f.n = (PFN_vk##n)gdpa(*out, "vk" #n);
  OC_FNS(OC_LOAD)
  if (!f.CreateRenderPass2) f.CreateRenderPass2 = (PFN_vkCreateRenderPass2)gdpa(*out, "vkCreateRenderPass2KHR");
  {
    std::lock_guard lk(g_mapMtx);
    g_dev[key(*out)] = f;
  }
  std::lock_guard lk(g_mtx);
  ++g_devices;
  return r;
}

VKAPI_ATTR void VKAPI_CALL DestroyDevice(VkDevice d, const VkAllocationCallbacks* a) {
  PFN_vkDestroyDevice fn = nullptr;
  {
    std::lock_guard lk(g_mapMtx);
    auto it = g_dev.find(key(d));
    if (it == g_dev.end()) return;
    fn = it->second.DestroyDevice;
    g_dev.erase(it);
  }
  {
    std::lock_guard lk(g_mtx);
    --g_devices;
  }
  fn(d, a);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice d, const char* name) {
#define OC_HOOK(n) \
  if (!std::strcmp(name, "vk" #n)) return dev(d)->n ? (PFN_vkVoidFunction)&n : nullptr;
  OC_FNS(OC_HOOK)
  if (!std::strcmp(name, "vkCreateRenderPass2KHR")) return dev(d)->CreateRenderPass2 ? (PFN_vkVoidFunction)&CreateRenderPass2 : nullptr;
  if (!std::strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)&GetDeviceProcAddr;
  if (!std::strcmp(name, "vkDestroyDevice")) return (PFN_vkVoidFunction)&DestroyDevice;
  return dev(d)->gdpa(d, name);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetInstanceProcAddr(VkInstance i, const char* name) {
  if (!std::strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)&GetInstanceProcAddr;
  if (!std::strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)&CreateInstance;
  if (!std::strcmp(name, "vkDestroyInstance")) return (PFN_vkVoidFunction)&DestroyInstance;
  if (!std::strcmp(name, "vkCreateDevice")) return (PFN_vkVoidFunction)&CreateDevice;
  if (!std::strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)&GetDeviceProcAddr;
  if (!i) return nullptr;
  PFN_vkGetInstanceProcAddr gipa = nullptr;
  {
    std::lock_guard lk(g_mapMtx);
    auto it = g_inst.find(key(i));
    if (it != g_inst.end()) gipa = it->second.gipa;
  }
  return gipa ? gipa(i, name) : nullptr;
}

}  // namespace

OC_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* v) {
  if (v->loaderLayerInterfaceVersion > 2) v->loaderLayerInterfaceVersion = 2;
  v->pfnGetInstanceProcAddr = &GetInstanceProcAddr;
  v->pfnGetDeviceProcAddr = &GetDeviceProcAddr;
  v->pfnGetPhysicalDeviceProcAddr = nullptr;
  return VK_SUCCESS;
}
OC_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance i, const char* n) {
  return GetInstanceProcAddr(i, n);
}
OC_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice d, const char* n) {
  return GetDeviceProcAddr(d, n);
}
