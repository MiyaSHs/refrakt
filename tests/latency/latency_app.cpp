// SPDX-License-Identifier: MIT-0
// refrakt-latency-app: tiny Vulkan (XCB) app for the latency bench.
//
// Every frame it fills the window with a grey that cycles per frame and draws
// the 32-bit frame id as a row of black/white blocks in the top-left corner
// (block 0 = always white marker, blocks 1..32 = bits, MSB first), so a
// downstream observer (e.g. the refrakt layer in gamescope) can decode which
// frame it is looking at. It logs CSV per frame:
//   frame,t_acquire_ns,t_present_ns,t_done_ns
// t_* are CLOCK_MONOTONIC. t_done is when vkWaitForPresentKHR returned for
// that present id (VK_KHR_present_wait), or 0 if unsupported.
//
// Usage: refrakt-latency-app [--frames N] [--out file.csv] [--width W]
//                            [--height H] [--mailbox] [--block PX]
//                            [--wait-prev] [--sdl] [--images N]
//                            [--gpu-load K] [--in-flight N] [--cpu-us U]
// --wait-prev: wait for present N-1 to be displayed before acquiring frame N
//              (max-frame-latency 1, like Reflex); default: free-running FIFO.
// --gpu-load:  K full-size blits between two 4096x4096 RGBA16F images per frame
//              (a GPU-bound game; K ~ 40-80 gives 15-30 ms on an RTX 5060 Ti).
// --in-flight: frames the app lets the GPU run behind (fence ring, default 2;
//              DXVK's default frame latency is 3).
// --cpu-us:    busy CPU time per frame after the input sample (game simulation).
// t_acquire is the "input sample" (after the app's own frame-slot fence wait).
// --sdl:       window via SDL3 (honours SDL_VIDEODRIVER, e.g. wayland for a
//              native Wayland surface) instead of raw XCB (built with SDL3 only).

#ifdef REFRAKT_LATENCY_SDL
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#endif
#include <xcb/xcb.h>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_xcb.h>

// Vulkan create-info structs are initialised with only sType on purpose.
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <time.h>
#include <vector>

namespace {

uint64_t nowNs() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

#define CHECK(x)                                                         \
  do {                                                                   \
    VkResult r_ = (x);                                                   \
    if (r_ != VK_SUCCESS) {                                              \
      std::fprintf(stderr, "%s:%d %s -> %d\n", __FILE__, __LINE__, #x, r_); \
      std::exit(1);                                                      \
    }                                                                    \
  } while (0)

struct Opts {
  uint32_t frames = 600, width = 1280, height = 720, block = 24;
  bool mailbox = false, waitPrev = false, sdl = false, hdr10 = false;
  uint32_t images = 3, gpuLoad = 0, inFlight = 2, cpuUs = 0;
  std::string out = "latency.csv";
};

Opts parse(int argc, char** argv) {
  Opts o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (a == "--frames") o.frames = uint32_t(std::atoi(next()));
    else if (a == "--out") o.out = next();
    else if (a == "--width") o.width = uint32_t(std::atoi(next()));
    else if (a == "--height") o.height = uint32_t(std::atoi(next()));
    else if (a == "--block") o.block = uint32_t(std::atoi(next()));
    else if (a == "--mailbox") o.mailbox = true;
    else if (a == "--wait-prev") o.waitPrev = true;
    else if (a == "--sdl") o.sdl = true;
    else if (a == "--hdr10") o.hdr10 = true;  // prefer an HDR10 (ST2084) swapchain if offered
    else if (a == "--features") {
#ifdef REFRAKT_LATENCY_SDL
      std::puts("xcb sdl");
#else
      std::puts("xcb");
#endif
      std::exit(0);
    }
    else if (a == "--images") o.images = uint32_t(std::atoi(next()));
    else if (a == "--gpu-load") o.gpuLoad = uint32_t(std::atoi(next()));
    else if (a == "--in-flight") o.inFlight = std::clamp(uint32_t(std::atoi(next())), 1u, 4u);
    else if (a == "--cpu-us") o.cpuUs = uint32_t(std::atoi(next()));
    else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); std::exit(2); }
  }
  return o;
}

struct Record { uint64_t acquire = 0, present = 0, done = 0; };

}  // namespace

int main(int argc, char** argv) {
  const Opts opt = parse(argc, argv);

  // ---- window (XCB; works under Xwayland in kwin and inside gamescope) ----
#ifdef REFRAKT_LATENCY_SDL
  SDL_Window* sdlWin = nullptr;
  if (opt.sdl) {
    if (!SDL_Init(SDL_INIT_VIDEO)) { std::fprintf(stderr, "SDL_Init: %s\n", SDL_GetError()); return 1; }
    sdlWin = SDL_CreateWindow("refrakt-latency", int(opt.width), int(opt.height), SDL_WINDOW_VULKAN | SDL_WINDOW_FULLSCREEN);
    if (!sdlWin) { std::fprintf(stderr, "SDL_CreateWindow: %s\n", SDL_GetError()); return 1; }
    std::fprintf(stderr, "sdl video driver: %s\n", SDL_GetCurrentVideoDriver());
  }
#else
  if (opt.sdl) { std::fprintf(stderr, "built without SDL3\n"); return 2; }
#endif
  xcb_connection_t* conn = nullptr;
  xcb_window_t win = 0;
  if (!opt.sdl) {
  int screenNum = 0;
  conn = xcb_connect(nullptr, &screenNum);
  if (xcb_connection_has_error(conn)) { std::fprintf(stderr, "no X display\n"); return 1; }
  xcb_screen_iterator_t it = xcb_setup_roots_iterator(xcb_get_setup(conn));
  for (int i = 0; i < screenNum; ++i) xcb_screen_next(&it);
  xcb_screen_t* screen = it.data;
  win = xcb_generate_id(conn);
  uint32_t evmask = XCB_EVENT_MASK_STRUCTURE_NOTIFY;
  xcb_create_window(conn, XCB_COPY_FROM_PARENT, win, screen->root, 0, 0,
                    uint16_t(opt.width), uint16_t(opt.height), 0,
                    XCB_WINDOW_CLASS_INPUT_OUTPUT, screen->root_visual,
                    XCB_CW_EVENT_MASK, &evmask);
  const char* title = "refrakt-latency";
  xcb_change_property(conn, XCB_PROP_MODE_REPLACE, win, XCB_ATOM_WM_NAME,
                      XCB_ATOM_STRING, 8, uint32_t(std::strlen(title)), title);
  xcb_map_window(conn, win);
  xcb_flush(conn);
  }

  // ---- instance / surface ----
  std::vector<const char*> instExt{VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_XCB_SURFACE_EXTENSION_NAME};
#ifdef REFRAKT_LATENCY_SDL
  if (opt.sdl) {
    Uint32 n = 0;
    const char* const* e = SDL_Vulkan_GetInstanceExtensions(&n);
    instExt.assign(e, e + n);
  }
#endif
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "refrakt-latency-app";
  app.apiVersion = VK_API_VERSION_1_2;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  ici.enabledExtensionCount = uint32_t(instExt.size());
  ici.ppEnabledExtensionNames = instExt.data();
  VkInstance inst;
  CHECK(vkCreateInstance(&ici, nullptr, &inst));

  VkSurfaceKHR surface = VK_NULL_HANDLE;
#ifdef REFRAKT_LATENCY_SDL
  if (opt.sdl && !SDL_Vulkan_CreateSurface(sdlWin, inst, nullptr, &surface)) {
    std::fprintf(stderr, "SDL_Vulkan_CreateSurface: %s\n", SDL_GetError());
    return 1;
  }
#endif
  if (!opt.sdl) {
    VkXcbSurfaceCreateInfoKHR sci{VK_STRUCTURE_TYPE_XCB_SURFACE_CREATE_INFO_KHR};
    sci.connection = conn;
    sci.window = win;
    CHECK(vkCreateXcbSurfaceKHR(inst, &sci, nullptr, &surface));
  }

  // ---- device ----
  uint32_t nPhys = 0;
  vkEnumeratePhysicalDevices(inst, &nPhys, nullptr);
  std::vector<VkPhysicalDevice> phys(nPhys);
  vkEnumeratePhysicalDevices(inst, &nPhys, phys.data());
  VkPhysicalDevice pd = VK_NULL_HANDLE;
  uint32_t qfam = 0;
  for (auto p : phys) {
    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(p, &n, nullptr);
    std::vector<VkQueueFamilyProperties> q(n);
    vkGetPhysicalDeviceQueueFamilyProperties(p, &n, q.data());
    for (uint32_t i = 0; i < n; ++i) {
      VkBool32 sup = VK_FALSE;
      vkGetPhysicalDeviceSurfaceSupportKHR(p, i, surface, &sup);
      if (sup && (q[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { pd = p; qfam = i; break; }
    }
    if (pd) break;
  }
  if (!pd) { std::fprintf(stderr, "no presentable device\n"); return 1; }

  uint32_t nExt = 0;
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &nExt, nullptr);
  std::vector<VkExtensionProperties> exts(nExt);
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &nExt, exts.data());
  auto has = [&](const char* n) {
    for (auto& e : exts) if (!std::strcmp(e.extensionName, n)) return true;
    return false;
  };
  std::vector<const char*> devExt{VK_KHR_SWAPCHAIN_EXTENSION_NAME};
  bool presentWait = has(VK_KHR_PRESENT_ID_EXTENSION_NAME) && has(VK_KHR_PRESENT_WAIT_EXTENSION_NAME);

  VkPhysicalDevicePresentWaitFeaturesKHR pwf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR};
  VkPhysicalDevicePresentIdFeaturesKHR pif{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR};
  pif.pNext = &pwf;
  if (presentWait) {
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &pif;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    presentWait = pif.presentId && pwf.presentWait;
  }
  if (presentWait) {
    devExt.push_back(VK_KHR_PRESENT_ID_EXTENSION_NAME);
    devExt.push_back(VK_KHR_PRESENT_WAIT_EXTENSION_NAME);
  }
  std::fprintf(stderr, "present_wait: %s\n", presentWait ? "yes" : "no");

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = qfam;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = presentWait ? &pif : nullptr;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = uint32_t(devExt.size());
  dci.ppEnabledExtensionNames = devExt.data();
  VkDevice dev;
  CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
  VkQueue queue;
  vkGetDeviceQueue(dev, qfam, 0, &queue);
  auto pWaitForPresent = presentWait
      ? reinterpret_cast<PFN_vkWaitForPresentKHR>(vkGetDeviceProcAddr(dev, "vkWaitForPresentKHR"))
      : nullptr;

  // ---- swapchain ----
  VkSurfaceCapabilitiesKHR caps;
  CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surface, &caps));
  uint32_t nFmt = 0;
  vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface, &nFmt, nullptr);
  std::vector<VkSurfaceFormatKHR> fmts(nFmt);
  vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface, &nFmt, fmts.data());
  VkSurfaceFormatKHR fmt = fmts[0];
  for (auto& f : fmts)
    if (f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) { fmt = f; break; }
  if (opt.hdr10) {
    bool found = false;
    for (auto& f : fmts)
      if (f.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT &&
          (f.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || f.format == VK_FORMAT_A2R10G10B10_UNORM_PACK32)) {
        fmt = f;
        found = true;
        break;
      }
    std::fprintf(stderr, "hdr10 surface format %s (fmt %d cs %d)\n", found ? "found" : "NOT offered", fmt.format,
                 fmt.colorSpace);
  }
  VkExtent2D extent = caps.currentExtent;
  if (extent.width == UINT32_MAX) extent = {opt.width, opt.height};
  if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
    std::fprintf(stderr, "swapchain lacks TRANSFER_DST\n");
    return 1;
  }
  VkSwapchainCreateInfoKHR swci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
  swci.surface = surface;
  swci.minImageCount = std::max(caps.minImageCount, opt.images);
  if (caps.maxImageCount) swci.minImageCount = std::min(swci.minImageCount, caps.maxImageCount);
  swci.imageFormat = fmt.format;
  swci.imageColorSpace = fmt.colorSpace;
  swci.imageExtent = extent;
  swci.imageArrayLayers = 1;
  swci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  swci.preTransform = caps.currentTransform;
  swci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
  swci.presentMode = opt.mailbox ? VK_PRESENT_MODE_MAILBOX_KHR : VK_PRESENT_MODE_FIFO_KHR;
  swci.clipped = VK_TRUE;
  VkSwapchainKHR swapchain;
  CHECK(vkCreateSwapchainKHR(dev, &swci, nullptr, &swapchain));
  uint32_t nImg = 0;
  vkGetSwapchainImagesKHR(dev, swapchain, &nImg, nullptr);
  std::vector<VkImage> images(nImg);
  vkGetSwapchainImagesKHR(dev, swapchain, &nImg, images.data());

  // ---- staging buffer: one white block and one black block ----
  const uint32_t B = opt.block;
  const VkDeviceSize blockBytes = VkDeviceSize(B) * B * 4;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.size = blockBytes * 2;
  bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  VkBuffer staging;
  CHECK(vkCreateBuffer(dev, &bci, nullptr, &staging));
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(dev, staging, &mr);
  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  uint32_t memType = UINT32_MAX;
  for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) { memType = i; break; }
  }
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.allocationSize = mr.size;
  mai.memoryTypeIndex = memType;
  VkDeviceMemory mem;
  CHECK(vkAllocateMemory(dev, &mai, nullptr, &mem));
  CHECK(vkBindBufferMemory(dev, staging, mem, 0));
  void* mapped = nullptr;
  CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &mapped));
  std::memset(mapped, 0xff, size_t(blockBytes));
  std::memset(static_cast<char*>(mapped) + blockBytes, 0x00, size_t(blockBytes));
  for (VkDeviceSize i = 3; i < blockBytes * 2; i += 4) static_cast<uint8_t*>(mapped)[i] = 0xff;

  // ---- per-frame resources ----
  constexpr uint32_t kMaxInFlight = 4;
  const uint32_t kInFlight = opt.inFlight;
  VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpci.queueFamilyIndex = qfam;
  VkCommandPool pool;
  CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));
  VkCommandBuffer cmds[kMaxInFlight];
  VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cbai.commandPool = pool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = kInFlight;
  CHECK(vkAllocateCommandBuffers(dev, &cbai, cmds));
  VkSemaphore acquired[kMaxInFlight];
  VkFence fences[kMaxInFlight];
  std::vector<VkSemaphore> rendered(nImg);  // per swapchain image
  VkSemaphoreCreateInfo semci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
  for (uint32_t i = 0; i < kInFlight; ++i) {
    CHECK(vkCreateSemaphore(dev, &semci, nullptr, &acquired[i]));
    CHECK(vkCreateFence(dev, &fci, nullptr, &fences[i]));
  }
  for (auto& s : rendered) CHECK(vkCreateSemaphore(dev, &semci, nullptr, &s));

  // ---- GPU load: two big images blitted back and forth ----
  constexpr uint32_t kLoadDim = 4096;
  VkImage loadImg[2] = {};
  VkDeviceMemory loadMem[2] = {};
  if (opt.gpuLoad) {
    for (int i = 0; i < 2; ++i) {
      VkImageCreateInfo ic{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      ic.imageType = VK_IMAGE_TYPE_2D;
      ic.format = VK_FORMAT_R16G16B16A16_SFLOAT;
      ic.extent = {kLoadDim, kLoadDim, 1};
      ic.mipLevels = ic.arrayLayers = 1;
      ic.samples = VK_SAMPLE_COUNT_1_BIT;
      ic.tiling = VK_IMAGE_TILING_OPTIMAL;
      ic.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      CHECK(vkCreateImage(dev, &ic, nullptr, &loadImg[i]));
      VkMemoryRequirements ir;
      vkGetImageMemoryRequirements(dev, loadImg[i], &ir);
      uint32_t t = UINT32_MAX;
      for (uint32_t k = 0; k < mp.memoryTypeCount; ++k)
        if ((ir.memoryTypeBits & (1u << k)) && (mp.memoryTypes[k].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) { t = k; break; }
      VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
      ai.allocationSize = ir.size;
      ai.memoryTypeIndex = t;
      CHECK(vkAllocateMemory(dev, &ai, nullptr, &loadMem[i]));
      CHECK(vkBindImageMemory(dev, loadImg[i], loadMem[i], 0));
    }
  }

  // ---- present-wait thread ----
  std::vector<Record> rec(opt.frames);
  std::mutex mtx;
  std::condition_variable cv;
  std::deque<uint64_t> pending;  // present ids (= frame + 1)
  std::atomic<bool> stop{false};
  std::thread waiter;
  if (opt.waitPrev && !presentWait) { std::fprintf(stderr, "--wait-prev needs present_wait\n"); return 1; }
  if (presentWait && !opt.waitPrev) {
    waiter = std::thread([&] {
      for (;;) {
        uint64_t id;
        {
          std::unique_lock lk(mtx);
          cv.wait(lk, [&] { return stop || !pending.empty(); });
          if (pending.empty()) return;
          id = pending.front();
          pending.pop_front();
        }
        VkResult r = pWaitForPresent(dev, swapchain, id, 1000000000ull);
        if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) rec[id - 1].done = nowNs();
      }
    });
  }

  // ---- loop ----
  const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  for (uint32_t f = 0; f < opt.frames; ++f) {
    const uint32_t slot = f % kInFlight;
    if (opt.waitPrev && f > 0) {  // max frame latency 1: previous frame must be on screen
      VkResult r = pWaitForPresent(dev, swapchain, f, 1000000000ull);
      if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) rec[f - 1].done = nowNs();
    }
    CHECK(vkWaitForFences(dev, 1, &fences[slot], VK_TRUE, UINT64_MAX));
    rec[f].acquire = nowNs();
    uint32_t idx = 0;
    VkResult ar = vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acquired[slot], VK_NULL_HANDLE, &idx);
    if (ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) { std::fprintf(stderr, "acquire %d\n", ar); break; }
    CHECK(vkResetFences(dev, 1, &fences[slot]));

    if (opt.cpuUs) {  // game simulation after the input sample
      const uint64_t until = rec[f].acquire + uint64_t(opt.cpuUs) * 1000;
      while (nowNs() < until) {}
    }
    VkCommandBuffer cb = cmds[slot];
    CHECK(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    CHECK(vkBeginCommandBuffer(cb, &bi));
    if (opt.gpuLoad) {
      VkImageMemoryBarrier lb[2] = {};
      for (int i = 0; i < 2; ++i) {
        lb[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        lb[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        lb[i].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        lb[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        lb[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        lb[i].srcQueueFamilyIndex = lb[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        lb[i].image = loadImg[i];
        lb[i].subresourceRange = range;
      }
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                           nullptr, 2, lb);
      VkImageBlit bl{};
      bl.srcSubresource = bl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      bl.srcOffsets[1] = bl.dstOffsets[1] = {int32_t(kLoadDim), int32_t(kLoadDim), 1};
      VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
      for (uint32_t k = 0; k < opt.gpuLoad; ++k) {
        vkCmdBlitImage(cb, loadImg[k & 1], VK_IMAGE_LAYOUT_GENERAL, loadImg[(k + 1) & 1], VK_IMAGE_LAYOUT_GENERAL, 1,
                       &bl, VK_FILTER_LINEAR);
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
      }
    }
    VkImageMemoryBarrier toDst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    toDst.srcAccessMask = 0;
    toDst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toDst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toDst.srcQueueFamilyIndex = toDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toDst.image = images[idx];
    toDst.subresourceRange = range;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &toDst);
    float g = float(f % 64) / 63.0f * 0.5f + 0.25f;
    VkClearColorValue clear{{g, g, g, 1.0f}};
    vkCmdClearColorImage(cb, images[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1, &range);
    // marker block + 32 id bits, MSB first
    VkBufferImageCopy regions[33];
    uint32_t nReg = 0;
    for (uint32_t b = 0; b < 33; ++b) {
      if ((b + 1) * B > extent.width || B > extent.height) break;
      bool white = b == 0 || ((f >> (31 - (b - 1))) & 1u);
      VkBufferImageCopy& r = regions[nReg++];
      r = {};
      r.bufferOffset = white ? 0 : blockBytes;
      r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      r.imageOffset = {int32_t(b * B), 0, 0};
      r.imageExtent = {B, B, 1};
    }
    vkCmdCopyBufferToImage(cb, staging, images[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, nReg, regions);
    VkImageMemoryBarrier toPresent = toDst;
    toPresent.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toPresent.dstAccessMask = 0;
    toPresent.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toPresent.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &toPresent);
    CHECK(vkEndCommandBuffer(cb));

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &acquired[slot];
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &rendered[idx];
    CHECK(vkQueueSubmit(queue, 1, &si, fences[slot]));

    uint64_t presentId = uint64_t(f) + 1;
    VkPresentIdKHR pid{VK_STRUCTURE_TYPE_PRESENT_ID_KHR};
    pid.swapchainCount = 1;
    pid.pPresentIds = &presentId;
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.pNext = presentWait ? &pid : nullptr;
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &rendered[idx];
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain;
    pi.pImageIndices = &idx;
    rec[f].present = nowNs();
    VkResult pr = vkQueuePresentKHR(queue, &pi);
    if (pr != VK_SUCCESS && pr != VK_SUBOPTIMAL_KHR) { std::fprintf(stderr, "present %d\n", pr); break; }
    if (presentWait && !opt.waitPrev) {
      std::lock_guard lk(mtx);
      pending.push_back(presentId);
      cv.notify_one();
    }
    // drain window events (non-blocking)
    if (conn)
      while (xcb_generic_event_t* ev = xcb_poll_for_event(conn)) std::free(ev);
#ifdef REFRAKT_LATENCY_SDL
    if (sdlWin) {
      SDL_Event ev;
      while (SDL_PollEvent(&ev)) {}
    }
#endif
  }

  if (opt.waitPrev && opt.frames) {
    VkResult r = pWaitForPresent(dev, swapchain, opt.frames, 1000000000ull);
    if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) rec[opt.frames - 1].done = nowNs();
  }
  vkDeviceWaitIdle(dev);
  if (waiter.joinable()) {
    { std::lock_guard lk(mtx); stop = true; }
    cv.notify_one();
    waiter.join();
  }

  FILE* out = std::fopen(opt.out.c_str(), "w");
  if (!out) { std::perror(opt.out.c_str()); return 1; }
  std::fprintf(out, "frame,t_acquire_ns,t_present_ns,t_done_ns\n");
  for (uint32_t f = 0; f < opt.frames; ++f)
    std::fprintf(out, "%u,%llu,%llu,%llu\n", f, (unsigned long long)rec[f].acquire,
                 (unsigned long long)rec[f].present, (unsigned long long)rec[f].done);
  std::fclose(out);

  for (auto s : rendered) vkDestroySemaphore(dev, s, nullptr);
  for (uint32_t i = 0; i < kInFlight; ++i) {
    vkDestroySemaphore(dev, acquired[i], nullptr);
    vkDestroyFence(dev, fences[i], nullptr);
  }
  vkDestroyCommandPool(dev, pool, nullptr);
  for (int i = 0; i < 2; ++i) {
    if (loadImg[i]) vkDestroyImage(dev, loadImg[i], nullptr);
    if (loadMem[i]) vkFreeMemory(dev, loadMem[i], nullptr);
  }
  vkUnmapMemory(dev, mem);
  vkDestroyBuffer(dev, staging, nullptr);
  vkFreeMemory(dev, mem, nullptr);
  vkDestroySwapchainKHR(dev, swapchain, nullptr);
  vkDestroyDevice(dev, nullptr);
  vkDestroySurfaceKHR(inst, surface, nullptr);
  vkDestroyInstance(inst, nullptr);
  if (conn) xcb_disconnect(conn);
#ifdef REFRAKT_LATENCY_SDL
  if (sdlWin) { SDL_DestroyWindow(sdlWin); SDL_Quit(); }
#endif
  return 0;
}
