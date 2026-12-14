// SPDX-License-Identifier: MIT-0
// refrakt-ngx-probe: offscreen check whether the driver's NGX core can create
// and evaluate DLSS (DLAA) on this machine. No window, no swapchain.
//   refrakt-ngx-probe [--init init|ext2|auto] [--feature rr|ss|lw] [--guides]
//   --feature lw: Reflex 2 Frame Warp (NGX feature 15) availability + create test
//                     [--size WxH] [--out-size WxH --quality q|b|p|u] [--frames N] [--depth16] [--no-features]
//   --out-size: output larger than --size (DLSS as an upscaler, e.g. post-mode feasibility);
//   --quality: NGX PerfQuality for it (quality / balanced / performance / ultra performance)
//                     [--cycles N] [--shutdown none|dev|null|old]
//   --cycles N: create device, init NGX, create+evaluate, destroy device; N times
//   (device recreation as gamescope does it). --shutdown: NGX shutdown after each pass.
//   --guides [asnr]: diffuse albedo / specular albedo / normals / roughness
#include "../src/dlss_logic.h"
#include "../src/ngx_feature.h"
#include "../src/ngx_runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace refrakt::dlss;

namespace {

struct Ctx {
  VkInstance inst = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t family = 0;
  VkCommandPool pool = VK_NULL_HANDLE;
  VkPhysicalDeviceMemoryProperties mem{};
};

struct Img {
  NgxImage n;
  VkDeviceMemory mem = VK_NULL_HANDLE;
};

uint32_t memType(const Ctx& c, uint32_t bits, VkMemoryPropertyFlags want) {
  for (uint32_t i = 0; i < c.mem.memoryTypeCount; ++i)
    if ((bits & (1u << i)) && (c.mem.memoryTypes[i].propertyFlags & want) == want) return i;
  return UINT32_MAX;
}

bool makeImage(Ctx& c, Img& out, VkFormat fmt, uint32_t w, uint32_t h, bool storage) {
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = fmt;
  ci.extent = {w, h, 1};
  ci.mipLevels = 1;
  ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
             VK_IMAGE_USAGE_TRANSFER_SRC_BIT | (storage ? VK_IMAGE_USAGE_STORAGE_BIT : 0);
  if (vkCreateImage(c.dev, &ci, nullptr, &out.n.image) != VK_SUCCESS) return false;
  VkMemoryRequirements req;
  vkGetImageMemoryRequirements(c.dev, out.n.image, &req);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = req.size;
  ai.memoryTypeIndex = memType(c, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (vkAllocateMemory(c.dev, &ai, nullptr, &out.mem) != VK_SUCCESS) return false;
  vkBindImageMemory(c.dev, out.n.image, out.mem, 0);
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = out.n.image;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = fmt;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (vkCreateImageView(c.dev, &vi, nullptr, &out.n.view) != VK_SUCCESS) return false;
  out.n.format = fmt;
  out.n.width = w;
  out.n.height = h;
  out.n.readWrite = storage;
  return true;
}

VkCommandBuffer beginCmd(Ctx& c) {
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = c.pool;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  vkAllocateCommandBuffers(c.dev, &ai, &cmd);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &bi);
  return cmd;
}

bool endSubmitWait(Ctx& c, VkCommandBuffer cmd) {
  vkEndCommandBuffer(cmd);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd;
  VkResult r = vkQueueSubmit(c.queue, 1, &si, VK_NULL_HANDLE);
  if (r == VK_SUCCESS) r = vkQueueWaitIdle(c.queue);
  vkFreeCommandBuffers(c.dev, c.pool, 1, &cmd);
  if (r != VK_SUCCESS) std::fprintf(stderr, "submit/wait failed: %d\n", r);
  return r == VK_SUCCESS;
}

void toGeneralAndClear(VkCommandBuffer cmd, VkImage img, const float rgba[4]) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcAccessMask = 0;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = img;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                       nullptr, 0, nullptr, 1, &b);
  VkClearColorValue cv{};
  std::memcpy(cv.float32, rgba, sizeof cv.float32);
  vkCmdClearColorImage(cmd, img, VK_IMAGE_LAYOUT_GENERAL, &cv, 1, &b.subresourceRange);
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                       nullptr, 0, nullptr, 1, &b);
}

bool hasExt(const std::vector<VkExtensionProperties>& v, const std::string& n) {
  for (auto& e : v)
    if (n == e.extensionName) return true;
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::string how = "auto", feat = "rr";
  bool guides = false, noFeatures = false, depth16 = false;
  std::string guideSet = "asnr";  // a=diffuse albedo s=specular albedo n=normals r=roughness
  uint32_t W = 1280, H = 720, OW = 0, OH = 0;
  int perfQuality = -1;
  int frames = 4, cycles = 1;
  std::string shutdownMode = "none";  // none | dev | null | old
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--init" && i + 1 < argc) how = argv[++i];
    else if (a == "--feature" && i + 1 < argc) feat = argv[++i];
    else if (a == "--guides") { guides = true; if (i + 1 < argc && argv[i + 1][0] != '-') guideSet = argv[++i]; }
    else if (a == "--no-features") noFeatures = true;
    else if (a == "--depth16") depth16 = true;
    else if (a == "--cycles" && i + 1 < argc) cycles = std::max(1, std::atoi(argv[++i]));
    else if (a == "--shutdown" && i + 1 < argc) shutdownMode = argv[++i];
    else if (a == "--frames" && i + 1 < argc) frames = std::atoi(argv[++i]);
    else if (a == "--size" && i + 1 < argc) std::sscanf(argv[++i], "%ux%u", &W, &H);
    else if (a == "--out-size" && i + 1 < argc) std::sscanf(argv[++i], "%ux%u", &OW, &OH);
    else if (a == "--quality" && i + 1 < argc) {
      char q = argv[++i][0];
      perfQuality = q == 'q' ? NVSDK_NGX_PerfQuality_Value_MaxQuality
                  : q == 'b' ? NVSDK_NGX_PerfQuality_Value_Balanced
                  : q == 'p' ? NVSDK_NGX_PerfQuality_Value_MaxPerf
                  : q == 'u' ? NVSDK_NGX_PerfQuality_Value_UltraPerformance
                             : NVSDK_NGX_PerfQuality_Value_DLAA;
    }
  }
  NgxCore& ngx = core();
  if (!ngx.load()) {
    std::printf("RESULT load=FAIL (libnvidia-ngx.so.1 not found or missing symbols)\n");
    return 2;
  }
  std::printf("core: %s (byo dir %s)\n", ngx.path.c_str(), ngx.byoDir.c_str());
  auto iexts = ngx.requiredInstanceExtensions();
  auto dexts = ngx.requiredDeviceExtensions();
  std::printf("NGX instance exts:");
  for (auto& e : iexts) std::printf(" %s", e.c_str());
  std::printf("\nNGX device exts:");
  for (auto& e : dexts) std::printf(" %s", e.c_str());
  std::printf("\n");

  Ctx c;
  std::vector<const char*> ie;
  for (auto& e : iexts) ie.push_back(e.c_str());
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "refrakt-ngx-probe";
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  ici.enabledExtensionCount = static_cast<uint32_t>(ie.size());
  ici.ppEnabledExtensionNames = ie.data();
  if (vkCreateInstance(&ici, nullptr, &c.inst) != VK_SUCCESS) {
    std::printf("RESULT vkCreateInstance failed\n");
    return 3;
  }
  uint32_t np = 0;
  vkEnumeratePhysicalDevices(c.inst, &np, nullptr);
  std::vector<VkPhysicalDevice> pds(np);
  vkEnumeratePhysicalDevices(c.inst, &np, pds.data());
  for (auto pd : pds) {
    VkPhysicalDeviceProperties pp;
    vkGetPhysicalDeviceProperties(pd, &pp);
    if (pp.vendorID == 0x10DE) {
      c.phys = pd;
      std::printf("GPU: %s\n", pp.deviceName);
      break;
    }
  }
  if (!c.phys) {
    std::printf("RESULT no NVIDIA GPU\n");
    return 3;
  }
  vkGetPhysicalDeviceMemoryProperties(c.phys, &c.mem);
  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &nq, nullptr);
  std::vector<VkQueueFamilyProperties> qf(nq);
  vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &nq, qf.data());
  for (uint32_t i = 0; i < nq; ++i)
    if (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
      c.family = i;
      break;
    }
  uint32_t ne = 0;
  vkEnumerateDeviceExtensionProperties(c.phys, nullptr, &ne, nullptr);
  std::vector<VkExtensionProperties> avail(ne);
  vkEnumerateDeviceExtensionProperties(c.phys, nullptr, &ne, avail.data());
  std::vector<const char*> de;
  for (auto& e : dexts) {
    if (hasExt(avail, e)) de.push_back(e.c_str());
    else std::printf("warning: device ext %s not available\n", e.c_str());
  }
  auto runOnce = [&](int pass) -> int {
  std::printf("--- pass %d ---\n", pass);
  float prio = 1.f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = c.family;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  f12.bufferDeviceAddress = noFeatures ? VK_FALSE : VK_TRUE;
  f12.timelineSemaphore = noFeatures ? VK_FALSE : VK_TRUE;
  VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  f2.pNext = &f12;
  if (!noFeatures) {
    f2.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    f2.features.shaderStorageImageReadWithoutFormat = VK_TRUE;
    f2.features.shaderInt16 = VK_TRUE;
  }
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = &f2;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = static_cast<uint32_t>(de.size());
  dci.ppEnabledExtensionNames = de.data();
  if (vkCreateDevice(c.phys, &dci, nullptr, &c.dev) != VK_SUCCESS) {
    std::printf("RESULT vkCreateDevice failed\n");
    return 3;
  }
  vkGetDeviceQueue(c.dev, c.family, 0, &c.queue);
  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.queueFamilyIndex = c.family;
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  vkCreateCommandPool(c.dev, &pci, nullptr, &c.pool);

  NVSDK_NGX_Result r = ngx.init(c.inst, c.phys, c.dev, vkGetInstanceProcAddr, vkGetDeviceProcAddr, how);
  std::printf("RESULT init(%s) = 0x%x %s\n", how.c_str(), r, resultName(r));
  if (!succeeded(r)) return 4;
  std::printf("caps: %s\n", capabilitySummary().c_str());

  Img color, out, depth, mv, alb, spec, nrm, rough;
  bool ok = makeImage(c, color, VK_FORMAT_R16G16B16A16_SFLOAT, W, H, true) &&
            makeImage(c, out, VK_FORMAT_R16G16B16A16_SFLOAT, OW ? OW : W, OH ? OH : H, true) &&
            makeImage(c, depth, depth16 ? VK_FORMAT_R16_SFLOAT : VK_FORMAT_R32_SFLOAT, W, H, false) &&
            makeImage(c, mv, VK_FORMAT_R16G16_SFLOAT, W, H, false);
  if (guides)
    ok = ok && makeImage(c, alb, VK_FORMAT_R8G8B8A8_UNORM, W, H, false) &&
         makeImage(c, spec, VK_FORMAT_R8G8B8A8_UNORM, W, H, false) &&
         makeImage(c, nrm, VK_FORMAT_R16G16B16A16_SFLOAT, W, H, false) &&
         makeImage(c, rough, VK_FORMAT_R8_UNORM, W, H, false);
  if (!ok) {
    std::printf("RESULT image creation failed\n");
    return 5;
  }
  VkCommandBuffer cmd = beginCmd(c);
  const float grey[4] = {0.5f, 0.25f, 0.125f, 1.f}, zero[4] = {0, 0, 0, 0}, half[4] = {0.5f, 0, 0, 0};
  const float albv[4] = {0.5f, 0.5f, 0.5f, 1}, specv[4] = {0.04f, 0.04f, 0.04f, 1},
              nrmv[4] = {0, 0, 1, 0}, roughv[4] = {0.5f, 0, 0, 0};
  toGeneralAndClear(cmd, color.n.image, grey);
  toGeneralAndClear(cmd, out.n.image, zero);
  toGeneralAndClear(cmd, depth.n.image, half);
  toGeneralAndClear(cmd, mv.n.image, zero);
  if (guides) {
    toGeneralAndClear(cmd, alb.n.image, albv);
    toGeneralAndClear(cmd, spec.n.image, specv);
    toGeneralAndClear(cmd, nrm.n.image, nrmv);
    toGeneralAndClear(cmd, rough.n.image, roughv);
  }
  endSubmitWait(c, cmd);

  if (feat == "lw") {
    // Reflex 2 Frame Warp (NGX feature 15, "latewarp") on the Linux core: is there a
    // Linux snippet the core can load? (docs/framewarp.md "Native Vulkan route")
    std::printf("caps: %s\n", latewarpCapabilitySummary().c_str());
    NVSDK_NGX_Parameter* p = nullptr;
    r = ngxCall([&] { return ngx.AllocateParameters(&p); });
    if (!succeeded(r) || !p) { std::printf("RESULT allocate = 0x%x %s\n", r, resultName(r)); return 6; }
    p->Set(NVSDK_NGX_Parameter_CreationNodeMask, 1u);
    p->Set(NVSDK_NGX_Parameter_VisibilityNodeMask, 1u);
    p->Set(NVSDK_NGX_Parameter_Width, W);
    p->Set(NVSDK_NGX_Parameter_Height, H);
    p->Set(NVSDK_NGX_Parameter_OutWidth, W);
    p->Set(NVSDK_NGX_Parameter_OutHeight, H);
    NVSDK_NGX_Handle* h = nullptr;
    cmd = beginCmd(c);
    r = ngxCall([&] { return ngx.CreateFeature1(c.dev, cmd, static_cast<NVSDK_NGX_Feature>(kNgxFeatureLatewarp), p, &h); });
    endSubmitWait(c, cmd);
    std::printf("RESULT create(latewarp=15, %ux%u) = 0x%x %s handle=%p\n", W, H, r, resultName(r),
                static_cast<void*>(h));
    return succeeded(r) ? 0 : 6;
  }
  FeatureKind kind = feat == "ss" ? FeatureKind::SuperSampling : FeatureKind::RayReconstruction;
  DlaaFeature f;
  cmd = beginCmd(c);
  r = f.create(c.dev, cmd, kind, W, H, /*depthInverted*/ true, /*hwDepth*/ true, OW, OH, perfQuality);
  endSubmitWait(c, cmd);
  std::printf("RESULT create(%s, %ux%u -> %ux%u, quality %d) = 0x%x %s\n", featureKindName(kind), W, H,
              OW ? OW : W, OH ? OH : H, perfQuality, r, resultName(r));
  if (!succeeded(r)) return 6;
  auto has = [&](char ch) { return guideSet.find(ch) != std::string::npos; };
  GuideImages gi{has('a') ? &alb.n : nullptr, has('s') ? &spec.n : nullptr,
                 has('n') ? &nrm.n : nullptr, has('r') ? &rough.n : nullptr};
  int evalOk = 0;
  for (int i = 0; i < frames; ++i) {
    cmd = beginCmd(c);
    auto t0 = std::chrono::steady_clock::now();
    r = f.evaluate(cmd, color.n, out.n, depth.n, mv.n, mvScale(false), i == 0, 16.6f,
                   guides ? &gi : nullptr);
    bool sub = endSubmitWait(c, cmd);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("RESULT evaluate[%d] (guides=%d) = 0x%x %s submit=%s wall=%.2f ms\n", i, guides ? 1 : 0,
                r, resultName(r), sub ? "ok" : "FAIL", ms);
    if (succeeded(r) && sub) ++evalOk;
  }
  // Read back the centre pixel of the output.
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.size = 8;
  bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkBuffer buf;
  vkCreateBuffer(c.dev, &bci, nullptr, &buf);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(c.dev, buf, &req);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = req.size;
  ai.memoryTypeIndex = memType(c, req.memoryTypeBits,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  VkDeviceMemory bm;
  vkAllocateMemory(c.dev, &ai, nullptr, &bm);
  vkBindBufferMemory(c.dev, buf, bm, 0);
  cmd = beginCmd(c);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb,
                       0, nullptr, 0, nullptr);
  VkBufferImageCopy reg{};
  reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  reg.imageOffset = {static_cast<int32_t>(W / 2), static_cast<int32_t>(H / 2), 0};
  reg.imageExtent = {1, 1, 1};
  vkCmdCopyImageToBuffer(cmd, out.n.image, VK_IMAGE_LAYOUT_GENERAL, buf, 1, &reg);
  endSubmitWait(c, cmd);
  uint16_t* px = nullptr;
  vkMapMemory(c.dev, bm, 0, 8, 0, reinterpret_cast<void**>(&px));
  auto h2f = [](uint16_t h) {
    int e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp(static_cast<float>(m), -24)
                     : std::ldexp(static_cast<float>(m | 1024), e - 25);
    return (h & 0x8000) ? -v : v;
  };
  std::printf("output centre pixel = %.4f %.4f %.4f %.4f (input 0.5 0.25 0.125)\n", h2f(px[0]),
              h2f(px[1]), h2f(px[2]), h2f(px[3]));
  vkUnmapMemory(c.dev, bm);
  std::printf("RESULT summary feature=%s guides=%s evaluated=%d/%d\n", featureKindName(kind),
              guides ? guideSet.c_str() : "none", evalOk, frames);
  vkDeviceWaitIdle(c.dev);
  f.release();
  // NVSDK_NGX_VULKAN_Shutdown1 crashes on the driver core; --shutdown old
  // (no-argument NVSDK_NGX_VULKAN_Shutdown) works, see dlss_logic.h.
  // Intentionally leak the rest: process exits.
  if (shutdownMode == "dev" || shutdownMode == "null") {
    if (!ngx.Shutdown1) std::printf("RESULT shutdown: symbol missing\n");
    else {
      NVSDK_NGX_Result sr = ngx.Shutdown1(shutdownMode == "dev" ? c.dev : VK_NULL_HANDLE);
      std::printf("RESULT shutdown1(%s) = 0x%x %s\n", shutdownMode.c_str(), sr, resultName(sr));
    }
  } else if (shutdownMode == "old") {
    if (!ngx.Shutdown0) std::printf("RESULT shutdown: symbol missing\n");
    else {
      NVSDK_NGX_Result sr = ngx.Shutdown0();
      std::printf("RESULT shutdown() = 0x%x %s\n", sr, resultName(sr));
    }
  }
  if (pass + 1 < cycles) {  // leak the images; the device goes away
    vkDestroyCommandPool(c.dev, c.pool, nullptr);
    vkDestroyDevice(c.dev, nullptr);
    c.dev = VK_NULL_HANDLE;
  }
  return evalOk == frames ? 0 : 7;
  };
  int rc = 0;
  for (int pass = 0; pass < cycles && rc == 0; ++pass) rc = runOnce(pass);
  std::printf("RESULT cycles rc=%d\n", rc);
  return rc;
}
