// SPDX-License-Identifier: MIT-0
// GPU test: shared motion-vector textures for ReShade .fx effects.
//
// Temporal .fx effects read motion from a texture another effect writes
// (texMotionVectors, Deferred::MotionVectorsTex, MotVectTexVort: RG16F, delta
// UV, prev_uv = uv + mv). refrakt fills it from its own motion provider (RG16F
// px offsets, prev = p + m) when no effect in the chain writes it:
//
//  1. a reader of texMotionVectors asks for the provider (optional need) and sees
//     provider px / size;
//  2. same for Deferred::MotionVectorsTex (namespaced name);
//  3. no provider: the texture reads zero;
//  4. an effect that writes texMotionVectors is live: refrakt leaves it alone and
//     the reader sees the writer's values, not the provider's.
//
// Runs only with REFRAKT_GPU_TESTS=1 (else exit 77 = skipped): run it inside a
// hidden kwin_wayland --virtual like every GPU test (no window is created).
#include "refrakt_fx/fx_effect.h"
#include "fx_gpu_harness.h"

#include <refrakt/effect.h>
#include <refrakt/provider.h>
#include <refrakt/resources.h>

#include <vulkan/vulkan.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using namespace fxgpu;

static int g_fail = 0;
#define CHECK(c)                                                                  \
  do {                                                                            \
    if (!(c)) {                                                                   \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
      ++g_fail;                                                                   \
    }                                                                             \
  } while (0)

namespace {

// Readers put mv * 100 into rg (b = 0.5 marks "ran"); Write renders (0.3, 0.7).
const char* kFx = R"(
texture texMotionVectors { Width = BUFFER_WIDTH; Height = BUFFER_HEIGHT; Format = RG16F; };
sampler sMotionGlobal { Texture = texMotionVectors; MinFilter = POINT; MagFilter = POINT; };
namespace Deferred {
  texture MotionVectorsTex { Width = BUFFER_WIDTH; Height = BUFFER_HEIGHT; Format = RG16F; };
  sampler sMotionVectorsTex { Texture = MotionVectorsTex; MinFilter = POINT; MagFilter = POINT; };
}
void VS(in uint id : SV_VertexID, out float4 pos : SV_Position, out float2 uv : TEXCOORD)
{ uv.x = (id == 2) ? 2.0 : 0.0; uv.y = (id == 1) ? 2.0 : 0.0;
  pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0); }
float4 PSGlobal(float4 p : SV_Position, float2 uv : TEXCOORD) : SV_Target
{ return float4(tex2D(sMotionGlobal, uv).xy * 100.0, 0.5, 1.0); }
float4 PSDeferred(float4 p : SV_Position, float2 uv : TEXCOORD) : SV_Target
{ return float4(tex2D(Deferred::sMotionVectorsTex, uv).xy * 100.0, 0.5, 1.0); }
float2 PSWrite(float4 p : SV_Position, float2 uv : TEXCOORD) : SV_Target { return float2(0.003, 0.007); }
technique ReadGlobal { pass { VertexShader = VS; PixelShader = PSGlobal; } }
technique ReadDeferred { pass { VertexShader = VS; PixelShader = PSDeferred; } }
technique Write { pass { VertexShader = VS; PixelShader = PSWrite; RenderTarget = texMotionVectors; } }
)";

constexpr VkExtent2D kExt{640, 360};
constexpr float kMvPx[2] = {8.0f, -4.0f};  // provider value, px current -> previous

// A "motion" provider with a constant RG16F image (cleared by the test each frame).
class FakeMotion final : public refrakt::Provider {
 public:
  refrakt::ImageRef ref;
  std::string_view name() const override { return "motion"; }
  bool init(refrakt::FrameContext&) override { return true; }
  void record(refrakt::FrameContext&) override {}
  const refrakt::ImageRef* output() const override { return &ref; }
};

struct MotionImage {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  bool fresh = true;
  bool create(Gpu& g) {
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_R16G16_SFLOAT;
    ci.extent = {kExt.width, kExt.height, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (vkCreateImage(g.dev, &ci, nullptr, &image) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(g.dev, image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = g.memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (vkAllocateMemory(g.dev, &ai, nullptr, &mem) != VK_SUCCESS) return false;
    vkBindImageMemory(g.dev, image, mem, 0);
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = ci.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return vkCreateImageView(g.dev, &vi, nullptr, &view) == VK_SUCCESS;
  }
  // Record: (re)fill with kMvPx, leave it in GENERAL for the effects.
  void fill(VkCommandBuffer cmd) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = fresh ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
    fresh = false;
    VkClearColorValue v{};
    v.float32[0] = kMvPx[0];
    v.float32[1] = kMvPx[1];
    vkCmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL, &v, 1, &b.subresourceRange);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
  }
  void destroy(Gpu& g) {
    vkDestroyImageView(g.dev, view, nullptr);
    vkDestroyImage(g.dev, image, nullptr);
    vkFreeMemory(g.dev, mem, nullptr);
  }
};

bool hasMotionNeed(const refrakt::EffectInfo& inf) {
  for (const auto& [p, gate] : inf.optionalNeeds)
    if (p == "motion") return true;
  for (const auto& n : inf.needs)
    if (n == "motion") return true;
  return false;
}

std::unique_ptr<refrakt::Effect> ready(Frames& f, Target& t, const std::string& name, const fs::path& dir) {
  auto e = refrakt::fx::createEffect(name, dir);
  CHECK(e != nullptr);
  if (!e) return nullptr;
  refrakt::FrameContext c0 = f.ctx(t);
  CHECK(e->init(c0));
  const auto t0 = Clock::now();
  while (!e->ready() && std::chrono::duration<double>(Clock::now() - t0).count() < 120)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  CHECK(e->ready());
  return e;
}

}  // namespace

int main() {
  const char* gate = std::getenv("REFRAKT_GPU_TESTS");
  if (!gate || std::string(gate) != "1") {
    std::printf("skipped (set REFRAKT_GPU_TESTS=1; run inside a hidden kwin_wayland --virtual)\n");
    return 77;
  }
  const fs::path dir = fs::temp_directory_path() / ("refrakt-fxmv-" + std::to_string(::getpid()));
  fs::create_directories(dir / "cache");
  std::ofstream(dir / "Motion.fx") << kFx;

  Gpu g;
  if (!g.init()) {
    std::printf("skipped: no Vulkan device with a graphics+compute queue\n");
    return 77;
  }
  CHECK(refrakt::fx::registerEffects(dir) >= 3);
  const float want[3] = {kMvPx[0] / float(kExt.width) * 100.0f, kMvPx[1] / float(kExt.height) * 100.0f, 0.5f};
  const float zero[3] = {0.0f, 0.0f, 0.5f};
  const float written[3] = {0.3f, 0.7f, 0.5f};
  {
    refrakt::ResourcePool pool(g.dev, g.phys, &g.vk);
    refrakt::ShaderCache shaders(g.dev, g.phys, &g.vk, (dir / "cache").string());
    refrakt::ProviderSet withMotion, noMotion;
    MotionImage mimg;
    CHECK(mimg.create(g));
    {
      auto fm = std::make_unique<FakeMotion>();
      fm->ref = {mimg.image, mimg.view, VK_FORMAT_R16G16_SFLOAT, kExt, VK_IMAGE_LAYOUT_GENERAL};
      withMotion.add(std::move(fm));
    }
    Target t;
    CHECK(t.create(g, kExt));
    Frames f{g, pool, shaders, withMotion};
    {
      refrakt::FrameContext c0 = f.ctx(t);
      withMotion.init(c0);
    }
    float px[3];

    // 1 + 2: readers filled from the provider.
    for (const char* tech : {"ReadGlobal", "ReadDeferred"}) {
      const std::string name = std::string("fx:Motion.fx:") + tech;
      auto e = ready(f, t, name, dir);
      if (!e) continue;
      CHECK(hasMotionNeed(e->info()));
      for (int i = 0; i < 2; ++i)
        f.frame(t, [&](refrakt::FrameContext& c) { mimg.fill(c.cmd); e->record(c); });
      t.centre(g, px);
      std::printf("%s with provider: %.4f %.4f %.3f (want %.4f %.4f 0.5)\n", tech, px[0], px[1], px[2], want[0],
                  want[1]);
      CHECK(near3(px, want, 0.01f));
      vkDeviceWaitIdle(g.dev);
    }

    // 3: no provider -> zero motion.
    {
      Frames f2{g, pool, shaders, noMotion};
      f2.index = f.index;
      auto e = ready(f2, t, "fx:Motion.fx:ReadGlobal", dir);
      if (e) {
        for (int i = 0; i < 2; ++i) f2.frame(t, [&](refrakt::FrameContext& c) { e->record(c); });
        t.centre(g, px);
        std::printf("ReadGlobal without provider: %.4f %.4f %.3f (want 0 0 0.5)\n", px[0], px[1], px[2]);
        CHECK(near3(px, zero, 0.01f));
        vkDeviceWaitIdle(g.dev);
      }
      f.index = f2.index;
    }

    // 4: a writer is live -> refrakt does not overwrite the texture.
    {
      auto w = ready(f, t, "fx:Motion.fx:Write", dir);
      auto r = ready(f, t, "fx:Motion.fx:ReadGlobal", dir);
      if (w && r) {
        CHECK(!hasMotionNeed(w->info()));
        for (int i = 0; i < 2; ++i)
          f.frame(t, [&](refrakt::FrameContext& c) { mimg.fill(c.cmd); w->record(c); r->record(c); });
        t.centre(g, px);
        std::printf("ReadGlobal after Write: %.4f %.4f %.3f (want 0.3 0.7 0.5)\n", px[0], px[1], px[2]);
        CHECK(near3(px, written, 0.01f));
        vkDeviceWaitIdle(g.dev);
      }
      w.reset();
      // Writer gone: the reader is filled from the provider again.
      if (r) {
        for (int i = 0; i < 2; ++i)
          f.frame(t, [&](refrakt::FrameContext& c) { mimg.fill(c.cmd); r->record(c); });
        t.centre(g, px);
        std::printf("ReadGlobal after the writer is gone: %.4f %.4f %.3f\n", px[0], px[1], px[2]);
        CHECK(near3(px, want, 0.01f));
        vkDeviceWaitIdle(g.dev);
      }
    }
    t.destroy(g);
    mimg.destroy(g);
  }
  vkDestroyFence(g.dev, g.fence, nullptr);
  vkDestroyCommandPool(g.dev, g.cmdPool, nullptr);
  vkDestroyDevice(g.dev, nullptr);
  vkDestroyInstance(g.inst, nullptr);
  std::error_code ec;
  fs::remove_all(dir, ec);
  std::printf("%s\n", g_fail ? "FAIL" : "ok");
  return g_fail ? 1 : 0;
}
