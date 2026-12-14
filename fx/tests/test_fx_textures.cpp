// SPDX-License-Identifier: MIT-0
// GPU test: a ReShade .fx with its own (non-semantic) textures, render targets of
// different sizes and formats, run the ways refrakt hosts it:
//
//  1. layer / injector path: Chain on a graphics+compute queue (graphicsQueue =
//     true; also what the gamescope hook does in fx mode on its own graphics
//     queue). The async build finishes, the effect swaps in, and the output is
//     the colour the passes wrote through the custom textures.
//  2. direct FxEffect: createEffect + init + wait for ready() + record (how
//     tools/motion-eval drives an .fx; it broke when the build went async, the
//     textures did not exist yet right after init()).
//  3. post mode on a compute-only queue (graphicsQueue = false, gamescope's
//     composite queue): the .fx is refused cleanly with a warning, the frame
//     passes through unchanged, nothing crashes.
//
// Runs only with REFRAKT_GPU_TESTS=1 (else exit 77 = skipped): run it inside a
// hidden kwin_wayland --virtual like every GPU test (no window is created).
#include "refrakt_fx/fx_effect.h"
#include "fx_gpu_harness.h"

#include <refrakt/chain.h>
#include <refrakt/dispatch.h>
#include <refrakt/effect.h>
#include <refrakt/provider.h>
#include <refrakt/resources.h>

#include <vulkan/vulkan.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static int g_fail = 0;
#define CHECK(c)                                                                  \
  do {                                                                            \
    if (!(c)) {                                                                   \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
      ++g_fail;                                                                   \
    }                                                                             \
  } while (0)

using namespace fxgpu;

namespace {

// Pass 1 writes a constant into a 64x64 RGBA16F texture, pass 2 writes 0.5 into
// a quarter-res R8 texture, pass 3 combines both into the back buffer:
// expected output (0.25, 0.5, 0.75).
const char* kFx = R"(
texture BackBufferTex : COLOR;
sampler BackBuffer { Texture = BackBufferTex; };
texture tCustom { Width = 64; Height = 64; Format = RGBA16F; };
sampler sCustom { Texture = tCustom; };
texture tMask { Width = BUFFER_WIDTH / 4; Height = BUFFER_HEIGHT / 4; Format = R8; };
sampler sMask { Texture = tMask; };
void VS(in uint id : SV_VertexID, out float4 pos : SV_Position, out float2 uv : TEXCOORD)
{ uv.x = (id == 2) ? 2.0 : 0.0; uv.y = (id == 1) ? 2.0 : 0.0;
  pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0); }
float4 PSCustom(float4 p : SV_Position, float2 uv : TEXCOORD) : SV_Target { return float4(0.25, 0.5, 0.75, 1.0); }
float4 PSMask(float4 p : SV_Position, float2 uv : TEXCOORD) : SV_Target { return 0.5; }
float4 PSOut(float4 p : SV_Position, float2 uv : TEXCOORD) : SV_Target
{ return float4(tex2D(sCustom, uv).rgb * (tex2D(sMask, uv).r * 2.0), 1.0); }
technique CustomTex {
  pass { VertexShader = VS; PixelShader = PSCustom; RenderTarget = tCustom; }
  pass { VertexShader = VS; PixelShader = PSMask; RenderTarget = tMask; }
  pass { VertexShader = VS; PixelShader = PSOut; }
}
)";
const float kExpect[3] = {0.25f, 0.5f, 0.75f};

}  // namespace

int main() {
  const char* gate = std::getenv("REFRAKT_GPU_TESTS");
  if (!gate || std::string(gate) != "1") {
    std::printf("skipped (set REFRAKT_GPU_TESTS=1; run inside a hidden kwin_wayland --virtual)\n");
    return 77;
  }
  const fs::path dir = fs::temp_directory_path() / ("refrakt-fxtex-" + std::to_string(::getpid()));
  fs::create_directories(dir / "cache");
  std::ofstream(dir / "CustomTex.fx") << kFx;

  Gpu g;
  if (!g.init()) {
    std::printf("skipped: no Vulkan device with a graphics+compute queue\n");
    return 77;
  }
  CHECK(refrakt::fx::registerEffects(dir) >= 1);
  const std::string fxName = "fx:CustomTex.fx:CustomTex";
  const float clear[3] = {kClear.float32[0], kClear.float32[1], kClear.float32[2]};
  {
    refrakt::ResourcePool pool(g.dev, g.phys, &g.vk);
    refrakt::ShaderCache shaders(g.dev, g.phys, &g.vk, (dir / "cache").string());
    refrakt::ProviderSet providers;
    Target t;
    CHECK(t.create(g, {640, 360}));
    Frames f{g, pool, shaders, providers};
    float px[3];

    // 1. layer / injector (and gamescope-hook fx mode): chain on a graphics queue.
    {
      refrakt::Chain chain;
      refrakt::Config cfg;
      cfg.chain = {fxName};
      chain.configure(cfg);
      // The chain swaps a still-building .fx in at once and skips it until it is
      // ready ("still building" warning): present until it really runs.
      const auto t0 = Clock::now();
      int frames = 0;
      while (std::chrono::duration<double>(Clock::now() - t0).count() < 120) {
        f.frame(t, [&](refrakt::FrameContext& c) { chain.recordFrame(c); });
        ++frames;
        if (contains(chain.activeNames(), fxName) && !chain.building() &&
            !contains(chain.statusWarnings(), "still building"))
          break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      CHECK(contains(chain.activeNames(), fxName));
      for (int i = 0; i < 3; ++i) f.frame(t, [&](refrakt::FrameContext& c) { chain.recordFrame(c); });
      t.centre(g, px);
      std::printf("   running after %d frames, %.2f s\n", frames,
                  std::chrono::duration<double>(Clock::now() - t0).count());
      std::printf("1. chain, graphics queue: centre %.3f %.3f %.3f (want 0.25 0.5 0.75)\n", px[0], px[1], px[2]);
      CHECK(near3(px, kExpect, 0.01f));
      vkDeviceWaitIdle(g.dev);
    }

    // 2. direct FxEffect, as tools/motion-eval drives it: init, wait for ready(), record.
    {
      auto e = refrakt::fx::createEffect(fxName, dir);
      CHECK(e != nullptr);
      if (e) {
        refrakt::FrameContext c0 = f.ctx(t);
        CHECK(e->init(c0));
        const auto t0 = Clock::now();
        while (!e->ready() && std::chrono::duration<double>(Clock::now() - t0).count() < 120)
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(e->ready());
        for (int i = 0; i < 2; ++i) f.frame(t, [&](refrakt::FrameContext& c) { e->record(c); });
        t.centre(g, px);
        std::printf("2. direct effect after ready(): centre %.3f %.3f %.3f\n", px[0], px[1], px[2]);
        CHECK(near3(px, kExpect, 0.01f));
        vkDeviceWaitIdle(g.dev);
      }
    }

    // 3. post mode, compute-only queue: refused cleanly, frame passes through.
    {
      f.graphicsQueue = false;
      refrakt::Chain chain;
      refrakt::Config cfg;
      cfg.chain = {fxName};
      chain.configure(cfg);
      // (building() is false until the first frame starts the background creation)
      const auto t0 = Clock::now();
      do {
        f.frame(t, [&](refrakt::FrameContext& c) { chain.recordFrame(c); });
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      } while ((chain.building() || !contains(chain.statusWarnings(), "compute-only queue")) &&
               std::chrono::duration<double>(Clock::now() - t0).count() < 60);
      for (int i = 0; i < 3; ++i) f.frame(t, [&](refrakt::FrameContext& c) { chain.recordFrame(c); });
      t.centre(g, px);
      const auto warn = chain.statusWarnings();
      std::printf("3. compute-only queue: centre %.3f %.3f %.3f (want the cleared frame), %zu warning(s)%s%s\n",
                  px[0], px[1], px[2], warn.size(), warn.empty() ? "" : ": ", warn.empty() ? "" : warn[0].c_str());
      CHECK(!contains(chain.activeNames(), fxName));
      CHECK(near3(px, clear, 0.01f));
      CHECK(contains(warn, "compute-only queue"));
      vkDeviceWaitIdle(g.dev);
      f.graphicsQueue = true;
    }
    t.destroy(g);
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
