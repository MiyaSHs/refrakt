// SPDX-License-Identifier: MIT-0
// Latency section of refrakt-panel: the plain-language choices and the
// refrakt.ini keys behind them. Pure C++ (no Qt), unit tested.
//
//   Automatic (default)      low_latency = auto,     fps_limit = 0
//   Off                      low_latency = off,      fps_limit = 0
//   Cap FPS at N             low_latency = limiter,  fps_limit = N
//   Lowest latency (Reflex)  low_latency = nv_sleep, fps_limit = 0
//   gamescope frame lead     nested_vblank_lead_us = 0 | 3000 | 6000  (refrakt run only)
//   NVIDIA Smooth Motion     smooth_motion = true|false              (refrakt run/inject)
// The last FPS cap is remembered in [panel] fps_cap so "Off" does not lose it.
//   Hold a frame rate         fps_target = N | 0  (lowers effect quality to keep N fps;
//                             the last N is remembered in [panel] fps_target)
#pragma once

#include "inidoc.h"

#include <string>

namespace refrakt::panel {

enum class LatencyChoice { Off, Cap, Lowest, Auto };

struct LatencySettings {
    LatencyChoice choice = LatencyChoice::Auto;
    int capFps = 60;       // shown in the "Cap FPS at" field
    int leadUs = 6000;     // gamescope nested_vblank_lead_us (0 = stock gamescope)
    bool smoothMotion = false;
};

// Frame-lead presets offered by the panel (microseconds).
inline constexpr int kLeadOffUs = 0, kLead3Us = 3000, kLead6Us = 6000, kLeadDefaultUs = kLead6Us;

LatencySettings readLatency(const IniDoc& d);
// Writes every key of the section (idempotent).
void writeLatency(IniDoc& d, const LatencySettings& s);

// Frame-rate target ([general] fps_target, core fps_target.h): off = 0.
struct FpsTargetSetting {
    bool on = false;
    int fps = 60;  // shown in the field (remembered while off)
};
FpsTargetSetting readFpsTarget(const IniDoc& d);
void writeFpsTarget(IniDoc& d, const FpsTargetSetting& s);

// One-line explanation of what the latency choices act on, for the stats
// "mode" ("post", "injector", "gamescope" = refrakt's gamescope hook) or ""
// when no game is running.
std::string latencyModeText(const std::string& statsMode);

}  // namespace refrakt::panel
