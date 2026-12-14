// SPDX-License-Identifier: MIT-0
// GPU test: asynchronous effect build (core Chain + FxEffect). Offscreen, no
// window or swapchain: a compute+graphics queue and one RGBA16F image stand in
// for the layer's per-frame path.
//
//  1. chain = test_marker (a no-op effect that counts its records): active.
//  2. chain = a generated 40-pass .fx (unique source per run, so neither the
//     pipeline cache nor the driver's own cache can make it instant): while it
//     builds, recordFrame must stay fast and keep running test_marker (the old
//     chain); then the chain swaps to the .fx effect.
//  3. resize: the .fx effect rebuilds on its worker, frames keep flowing.
//
// Runs only with REFRAKT_GPU_TESTS=1 (else exit 77 = skipped): run it inside a
// hidden kwin_wayland --virtual like every GPU test (no window is created).
#include "refrakt_fx/fx_effect.h"

#include <refrakt/chain.h>
#include <refrakt/dispatch.h>
#include <refrakt/effect.h>
#include <refrakt/provider.h>
#include <refrakt/resources.h>

#include <vulkan/vulkan.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static int g_fail = 0;
#define CHECK(c)                                                         \
  do {                                                                   \
    if (!(c)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
      ++g_fail;                                                          \
    }                                                                    \
  } while (0)

namespace {

std::atomic<int> g_markerRecords{0};

class Marker final : public refrakt::Effect {
 public:
  Marker() { info_.name = "test_marker"; }
  const refrakt::EffectInfo& info() const override { return info_; }
  bool init(refrakt::FrameContext&) override { return true; }
  void setParam(std::string_view, float) override {}
  void record(refrakt::FrameContext&) override { ++g_markerRecords; }

 private:
  refrakt::EffectInfo info_;
};

std::string bigFx(int passes) {
  // Unique constant per run: no cache hit anywhere.
  const unsigned seed = unsigned(::getpid()) ^ unsigned(Clock::now().time_since_epoch().count());
  std::string s =
      "texture BackBufferTex : COLOR;\n"
      "sampler BackBuffer { Texture = BackBufferTex; };\n"
      "void VS(in uint id : SV_VertexID, out float4 pos : SV_Position, out float2 uv : TEXCOORD)\n"
      "{ uv.x = (id == 2) ? 2.0 : 0.0; uv.y = (id == 1) ? 2.0 : 0.0;\n"
      "  pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0); }\n";
  for (int i = 0; i < passes; ++i) {
    char buf[1024];
    std::snprintf(buf, sizeof buf,
                  "float4 PS%d(float4 p : SV_Position, float2 uv : TEXCOORD) : SV_Target\n"
                  "{ float3 c = tex2D(BackBuffer, uv).rgb; float a = %u.0 * 1e-9 + %d.0;\n"
                  "  [unroll] for (int k = 0; k < 48; ++k) {\n"
                  "    float2 o = float2(sin(a + k * 0.37), cos(a * 1.3 + k * 0.11)) * 0.002;\n"
                  "    c += tex2D(BackBuffer, uv + o).rgb * (0.001 + 0.0001 * frac(sin(k * a)));\n"
                  "    c = lerp(c, c.gbr, 0.001 * k); }\n"
                  "  return float4(saturate(c * 0.95), 1.0); }\n",
                  i, seed, i);
    s += buf;
  }
  s += "technique Big {\n";
  for (int i = 0; i < passes; ++i) s += "  pass { VertexShader = VS; PixelShader = PS" + std::to_string(i) + "; }\n";
  s += "}\n";
  return s;
}

struct Gpu {
  VkInstance inst = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t family = 0;
  VkCommandPool cmdPool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  refrakt::DeviceDispatch vk{};

  bool init() {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(inst, &n, pds.data());
    for (auto pd : pds) {
      uint32_t qn = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
      std::vector<VkQueueFamilyProperties> qs(qn);
      vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qs.data());
      for (uint32_t i = 0; i < qn; ++i)
        if ((qs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
          phys = pd;
          family = i;
          break;
        }
      VkPhysicalDeviceProperties pp;
      vkGetPhysicalDeviceProperties(pd, &pp);
      if (phys && pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) break;
    }
    if (!phys) return false;
    VkPhysicalDeviceFeatures feats;
    vkGetPhysicalDeviceFeatures(phys, &feats);
    float prio = 1.f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = &feats;
    if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) return false;
    vkGetDeviceQueue(dev, family, 0, &queue);
    if (!refrakt::loadDeviceDispatch(vk, inst, vkGetInstanceProcAddr, dev, vkGetDeviceProcAddr)) return false;
    refrakt::fx::setDeviceProcAddr(vkGetDeviceProcAddr);
    refrakt::fx::setPhysicalDeviceMemoryProperties(vkGetPhysicalDeviceMemoryProperties);
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = family;
    vkCreateCommandPool(dev, &cpi, nullptr, &cmdPool);
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = cmdPool;
    cai.commandBufferCount = 1;
    vkAllocateCommandBuffers(dev, &cai, &cmd);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(dev, &fci, nullptr, &fence);
    return true;
  }
};

struct Target {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkExtent2D ext{};
  bool fresh = true;

  bool create(Gpu& g, VkExtent2D e) {
    ext = e;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    ci.extent = {e.width, e.height, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (vkCreateImage(g.dev, &ci, nullptr, &image) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(g.dev, image, &req);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(g.phys, &mp);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
      if ((req.memoryTypeBits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        ai.memoryTypeIndex = i;
        break;
      }
    if (vkAllocateMemory(g.dev, &ai, nullptr, &mem) != VK_SUCCESS) return false;
    vkBindImageMemory(g.dev, image, mem, 0);
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = ci.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    fresh = true;
    return vkCreateImageView(g.dev, &vi, nullptr, &view) == VK_SUCCESS;
  }
  void destroy(Gpu& g) {
    vkDestroyImageView(g.dev, view, nullptr);
    vkDestroyImage(g.dev, image, nullptr);
    vkFreeMemory(g.dev, mem, nullptr);
  }
};

struct Frames {
  Gpu& g;
  refrakt::Chain& chain;
  refrakt::ResourcePool& pool;
  refrakt::ShaderCache& shaders;
  refrakt::ProviderSet& providers;
  uint64_t index = 0;
  double lastMs = 0;

  // One "present": record the chain into a command buffer, submit, wait.
  // Returns the CPU time of Chain::recordFrame (the part that must not stall).
  bool frame(Target& t) {
    vkResetCommandBuffer(g.cmd, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(g.cmd, &bi);
    if (t.fresh) {
      VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
      b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
      b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.image = t.image;
      b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      vkCmdPipelineBarrier(g.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                           nullptr, 0, nullptr, 1, &b);
      t.fresh = false;
    }
    refrakt::FrameContext ctx;
    ctx.device = g.dev;
    ctx.phys = g.phys;
    ctx.vk = &g.vk;
    ctx.cmd = g.cmd;
    ctx.queueFamily = g.family;
    ctx.frameIndex = index;
    ctx.timeSeconds = double(index) / 60.0;
    ctx.deltaSeconds = 1.0 / 60.0;
    ctx.color = {t.image, t.view, VK_FORMAT_R16G16B16A16_SFLOAT, t.ext, VK_IMAGE_LAYOUT_GENERAL};
    ctx.providers = &providers;
    ctx.pool = &pool;
    ctx.shaders = &shaders;
    ctx.framesInFlight = 2;
    const auto t0 = Clock::now();
    chain.recordFrame(ctx);
    lastMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    vkEndCommandBuffer(g.cmd);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &g.cmd;
    if (vkQueueSubmit(g.queue, 1, &si, g.fence) != VK_SUCCESS) return false;
    vkWaitForFences(g.dev, 1, &g.fence, VK_TRUE, UINT64_MAX);
    vkResetFences(g.dev, 1, &g.fence);
    ++index;
    return true;
  }
};

bool contains(const std::vector<std::string>& v, const std::string& s) {
  for (const auto& x : v)
    if (x == s) return true;
  return false;
}

}  // namespace

int main() {
  const char* gate = std::getenv("REFRAKT_GPU_TESTS");
  if (!gate || std::string(gate) != "1") {
    std::printf("skipped (set REFRAKT_GPU_TESTS=1; run inside a hidden kwin_wayland --virtual)\n");
    return 77;
  }
  const fs::path dir = fs::temp_directory_path() / ("refrakt-async-" + std::to_string(::getpid()));
  fs::create_directories(dir / "cache");
  const int kPasses = 40;
  std::ofstream(dir / "Big.fx") << bigFx(kPasses);

  Gpu g;
  if (!g.init()) {
    std::printf("skipped: no Vulkan device with a graphics+compute queue\n");
    return 77;
  }
  refrakt::registerEffect("test_marker", [] { return std::unique_ptr<refrakt::Effect>(new Marker()); });
  CHECK(refrakt::fx::registerEffects(dir) >= 1);
  const std::string fxName = "fx:Big.fx:Big";

  int rc = 0;
  {
    refrakt::ResourcePool pool(g.dev, g.phys, &g.vk);
    refrakt::ShaderCache shaders(g.dev, g.phys, &g.vk, (dir / "cache").string());
    refrakt::ProviderSet providers;
    refrakt::Chain chain;
    Target t;
    CHECK(t.create(g, {1280, 720}));
    Frames f{g, chain, pool, shaders, providers};

    // 1. marker chain.
    refrakt::Config cfg;
    cfg.chain = {"test_marker"};
    chain.configure(cfg);
    for (int i = 0; i < 200 && !contains(chain.activeNames(), "test_marker"); ++i) f.frame(t);
    CHECK(contains(chain.activeNames(), "test_marker"));

    // 2. big .fx: the old chain keeps running while it builds.
    cfg.chain = {fxName};
    chain.configure(cfg);
    const auto t0 = Clock::now();
    const int markerBefore = g_markerRecords.load();
    int framesBuilding = 0;
    double maxMs = 0, sumMs = 0;
    while (std::chrono::duration<double>(Clock::now() - t0).count() < 180) {
      f.frame(t);
      if (contains(chain.activeNames(), fxName)) break;
      ++framesBuilding;
      maxMs = std::max(maxMs, f.lastMs);
      sumMs += f.lastMs;
      std::this_thread::sleep_for(std::chrono::milliseconds(4));  // ~a 240 Hz present loop
    }
    const double buildS = std::chrono::duration<double>(Clock::now() - t0).count();
    const int markerDuring = g_markerRecords.load() - markerBefore;
    std::printf("build of %d passes: %.2f s, %d frames presented meanwhile (old chain recorded %d times), "
                "recordFrame max %.2f ms, mean %.3f ms\n",
                kPasses, buildS, framesBuilding, markerDuring, maxMs,
                framesBuilding ? sumMs / framesBuilding : 0.0);
    CHECK(contains(chain.activeNames(), fxName));
    CHECK(!contains(chain.activeNames(), "test_marker"));
    CHECK(framesBuilding >= 5);               // presenting continued during the build
    CHECK(markerDuring >= framesBuilding - 1);  // ... with the previous chain
    CHECK(maxMs < 100.0);                     // never stalled on the build
    for (int i = 0; i < 5; ++i) f.frame(t);   // the swapped-in chain runs

    // 3. resize: the .fx effect rebuilds on its worker; frames keep flowing.
    vkDeviceWaitIdle(g.dev);
    Target t2;
    CHECK(t2.create(g, {1600, 900}));
    double maxResize = 0;
    for (int i = 0; i < 30; ++i) {
      f.frame(t2);
      maxResize = std::max(maxResize, f.lastMs);
    }
    std::printf("after resize: recordFrame max %.2f ms over 30 frames\n", maxResize);
    CHECK(maxResize < 100.0);
    for (int i = 0; i < 2000 && chain.building(); ++i) f.frame(t2);
    vkDeviceWaitIdle(g.dev);
    t.destroy(g);
    t2.destroy(g);
  }
  vkDestroyFence(g.dev, g.fence, nullptr);
  vkDestroyCommandPool(g.dev, g.cmdPool, nullptr);
  vkDestroyDevice(g.dev, nullptr);
  vkDestroyInstance(g.inst, nullptr);
  std::error_code ec;
  fs::remove_all(dir, ec);
  if (g_fail) rc = 1;
  std::printf("%s\n", rc ? "FAIL" : "ok");
  return rc;
}
