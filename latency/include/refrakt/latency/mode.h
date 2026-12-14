// SPDX-License-Identifier: MIT-0
// Latency mode selection, matching `[general] low_latency = auto | off | limiter | nv_sleep`.
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace refrakt::latency {

enum class Mode : uint8_t {
  Off,      // pass-through, no pacing at all
  Limiter,  // refrakt's own pacing: CPU fps cap (fps_limit) and, in the game's
            // process (injector), the GPU queue gate (FrameGate)
  NvSleep,  // VK_NV_low_latency2 sleep; falls back to Limiter if unsupported
  Auto,     // default: injector -> NvSleep if the driver has it, else Limiter;
            // post mode (layer inside gamescope) -> Off (only a fps cap applies)
};

// Case-insensitive, surrounding whitespace ignored. Accepts aliases:
// "auto|default", "off|none|0|false", "limiter|limit|cpu", "nv_sleep|nv|reflex|low_latency2".
std::optional<Mode> parseMode(std::string_view s);
std::string_view modeName(Mode m);

// Where the layer runs and what the app does itself.
struct Context {
  bool injector = false;          // layer inside the game process (paces the game)
  bool appOwnsNvLatency = false;  // the app enabled VK_NV_low_latency2 itself (its own Reflex)
};

// What the layer should actually do given config + capabilities.
struct Plan {
  Mode effective = Mode::Off;
  bool useLimiter = false;    // run FrameLimiter::waitBeforePresent()
  bool useNvSleep = false;    // run NvLowLatency::sleep()
  bool useGate = false;       // run FrameGate::afterPresent() (injector only)
  bool afterPresent = false;  // pace after the present call (= before the game's next
                              // input sample) instead of before it (injector)
  double limiterFps = 0;      // target for the CPU limiter (0 = no limit)
  uint32_t nvMinIntervalUs = 0;  // minimumIntervalUs for vkSetLatencySleepModeNV
};

// fpsLimit = `fps_limit` from config (0 = unlimited).
// nvAvailable = NvLowLatency initialised and swapchain created with latency mode.
// Post mode (ctx.injector == false), unchanged from before `auto` existed:
//  NvSleep with fps_limit uses the driver's minimumIntervalUs (no CPU limiter);
//  NvSleep without support degrades to Limiter (only effective if fpsLimit > 0);
//  Limiter with fpsLimit == 0 is effectively Off; Auto = Off (+ cap if fpsLimit).
// Injector: everything runs after the present call; Limiter adds the queue gate
//  (so it is effective without a cap); Auto = NvSleep if available, else Limiter.
//  If the app owns VK_NV_low_latency2 refrakt never sleeps or gates (only a cap applies).
Plan makePlan(Mode requested, double fpsLimit, bool nvAvailable, const Context& ctx = {});

// Should the layer add VK_NV_low_latency2 at vkCreateDevice?
bool wantNvExtension(Mode requested, const Context& ctx);

}  // namespace refrakt::latency
