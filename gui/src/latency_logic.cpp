// SPDX-License-Identifier: MIT-0
#include "latency_logic.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace refrakt::panel {

static int toInt(const std::string& s, int def)
{
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || !std::isfinite(v)) return def;
    return int(std::lround(v));
}

LatencySettings readLatency(const IniDoc& d)
{
    LatencySettings s;
    const std::string ll = d.get("general", "low_latency", "auto");
    const int fps = std::max(0, toInt(d.get("general", "fps_limit", "0"), 0));
    const int remembered = toInt(d.get("panel", "fps_cap", "60"), 60);
    if (ll == "nv_sleep") s.choice = LatencyChoice::Lowest;
    else if (ll == "auto" && fps <= 0) s.choice = LatencyChoice::Auto;
    else if (ll == "limiter" || fps > 0) s.choice = LatencyChoice::Cap;  // the layer treats off+fps as a cap
    else s.choice = LatencyChoice::Off;
    s.capFps = std::clamp(fps > 0 ? fps : remembered, 1, 1000);
    const int lead = toInt(d.get("general", "nested_vblank_lead_us", "6000"), kLeadDefaultUs);
    s.leadUs = std::clamp(lead, 0, 50000);
    s.smoothMotion = d.getBool("general", "smooth_motion", false);
    return s;
}

FpsTargetSetting readFpsTarget(const IniDoc& d)
{
    FpsTargetSetting s;
    const std::string v = d.get("general", "fps_target", "0");
    const int fps = v == "off" || v == "false" ? 0 : std::max(0, toInt(v, 0));
    s.on = fps > 0;
    s.fps = std::clamp(fps > 0 ? fps : toInt(d.get("panel", "fps_target", "60"), 60), 10, 1000);
    return s;
}

void writeFpsTarget(IniDoc& d, const FpsTargetSetting& s)
{
    const int fps = std::clamp(s.fps, 10, 1000);
    d.set("general", "fps_target", s.on ? std::to_string(fps) : std::string("0"));
    d.set("panel", "fps_target", std::to_string(fps));
}

void writeLatency(IniDoc& d, const LatencySettings& s)
{
    const int cap = std::clamp(s.capFps, 1, 1000);
    switch (s.choice) {
    case LatencyChoice::Auto:
        d.set("general", "low_latency", "auto");
        d.set("general", "fps_limit", "0");
        break;
    case LatencyChoice::Off:
        d.set("general", "low_latency", "off");
        d.set("general", "fps_limit", "0");
        break;
    case LatencyChoice::Cap:
        d.set("general", "low_latency", "limiter");
        d.set("general", "fps_limit", std::to_string(cap));
        break;
    case LatencyChoice::Lowest:
        d.set("general", "low_latency", "nv_sleep");
        d.set("general", "fps_limit", "0");
        break;
    }
    d.set("panel", "fps_cap", std::to_string(cap));
    d.set("general", "nested_vblank_lead_us", std::to_string(std::clamp(s.leadUs, 0, 50000)));
    d.set("general", "smooth_motion", s.smoothMotion ? "true" : "false");
}

std::string latencyModeText(const std::string& m)
{
    if (m == "post")
        return "Post mode (refrakt run): refrakt runs inside gamescope, so these settings pace "
               "gamescope's output, not the game's own rendering.";
    if (m == "gamescope")
        return "Post mode via refrakt's gamescope hook: the FPS cap and Reflex-style sleep are not "
               "applied here; the frame lead below is what lowers latency.";
    if (m == "injector")
        return "Injector mode (refrakt inject): refrakt runs inside the game, so these settings pace "
               "the game itself.";
    return "No game running. In post mode (refrakt run) these settings pace gamescope; in injector "
           "mode (refrakt inject) they pace the game.";
}

}  // namespace refrakt::panel
