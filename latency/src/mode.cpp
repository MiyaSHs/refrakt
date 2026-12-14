// SPDX-License-Identifier: MIT-0
#include "refrakt/latency/mode.h"

#include <cctype>
#include <cmath>
#include <string>

namespace refrakt::latency {

std::optional<Mode> parseMode(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  std::string v(s);
  for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (v == "auto" || v == "default") return Mode::Auto;
  if (v == "off" || v == "none" || v == "0" || v == "false" || v.empty()) return Mode::Off;
  if (v == "limiter" || v == "limit" || v == "cpu") return Mode::Limiter;
  if (v == "nv_sleep" || v == "nv" || v == "reflex" || v == "low_latency2") return Mode::NvSleep;
  return std::nullopt;
}

std::string_view modeName(Mode m) {
  switch (m) {
    case Mode::Off: return "off";
    case Mode::Limiter: return "limiter";
    case Mode::NvSleep: return "nv_sleep";
    case Mode::Auto: return "auto";
  }
  return "off";
}

bool wantNvExtension(Mode requested, const Context& ctx) {
  if (ctx.appOwnsNvLatency) return false;
  return requested == Mode::NvSleep || (requested == Mode::Auto && ctx.injector);
}

Plan makePlan(Mode requested, double fpsLimit, bool nvAvailable, const Context& ctx) {
  Plan p;
  const bool capped = fpsLimit > 0 && std::isfinite(fpsLimit);
  if (ctx.appOwnsNvLatency) nvAvailable = false;
  const bool wasAuto = requested == Mode::Auto;
  if (requested == Mode::Auto) {
    if (!ctx.injector || ctx.appOwnsNvLatency)
      requested = capped ? Mode::Limiter : Mode::Off;  // a cap still means "cap"
    else
      requested = nvAvailable ? Mode::NvSleep : Mode::Limiter;
  }
  // The app's own Reflex already paces its queue: no gate on top, only a cap.
  const bool gate = ctx.injector && !ctx.appOwnsNvLatency;
  if (requested == Mode::NvSleep && nvAvailable) {
    p.effective = Mode::NvSleep;
    p.useNvSleep = true;
    p.afterPresent = ctx.injector;
    // auto: NV sleep plus the queue gate as a bound (docs/latency-results.md:
    // NV sleep alone leaves a 3-deep queue partly filled, the gate alone does
    // nothing at depth 2; together they win in both).
    p.useGate = wasAuto && gate;
    if (capped) p.nvMinIntervalUs = static_cast<uint32_t>(std::lround(1e6 / fpsLimit));
    return p;
  }
  if (requested == Mode::Limiter || requested == Mode::NvSleep) {
    p.useLimiter = capped;
    p.limiterFps = capped ? fpsLimit : 0;
    p.useGate = gate;
    if (p.useLimiter || p.useGate) {
      p.effective = Mode::Limiter;
      p.afterPresent = ctx.injector;
    }
  }
  return p;
}

}  // namespace refrakt::latency
