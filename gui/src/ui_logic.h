// SPDX-License-Identifier: MIT-0
// Plain-language helpers for refrakt-panel v2 (pure C++, no Qt, unit tested):
// friendly effect names/categories/descriptions, preset summaries (cost and
// one-line description parsed from the preset's comment header), slider steps,
// the status strip's depth/latency wording.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace refrakt::panel {

// Category ids in display order.
enum class Category { Lighting, Color, Detail, Lens, Temporal, Ai, ReShade, Tools };
const std::vector<Category>& allCategories();
std::string categoryTitle(Category c);  // "Lighting & shadows", ...

struct EffectInfo {
    std::string title;        // "Ambient occlusion"
    Category category = Category::Tools;
    std::string description;  // one sentence, plain language
    bool advanced = false;    // debug/tools: listed last, hidden in the quick picker
};
// Known effects get curated text; `fx:<file>:<technique>` (ReShade) and unknown
// names get a generic one built from the name.
EffectInfo effectInfo(const std::string& name);

// Preset file -> summary. Reads `; refrakt preset "Name": <description>` and
// "1080p <x> ms, 4K <y> ms" from the leading comment block.
struct PresetSummary {
    std::string description;  // first sentence of the header, "" if none
    double cost1080 = -1;     // ms, -1 unknown
    double cost4k = -1;
    bool needsDepth = false;  // chain uses depth (AO, fog, DoF, GI)
    std::vector<std::string> chain;
};
PresetSummary summarizePreset(const std::string& text);
// "≈0.8 ms" / "≈5.2 ms" / "" (unknown) for the 1080p figure.
std::string costLabel(double ms);

// Preset availability, as `refrakt preset list --json --all` reports it (the CLI
// owns the rule: a preset is hidden while an effect it uses is not installed).
// known=false (CLI not run yet or failed): everything is shown. The current
// preset stays visible so the picker never loses the selected look.
struct PresetAvailability {
    bool known = false;
    std::map<std::string, std::vector<std::string>> missing;  // name -> effects not installed ([] = ok)
};
bool presetVisible(const PresetAvailability& a, const std::string& name, const std::string& current);

// Slider step for a float range: a "nice" 1/2/5 x 10^n close to range/100.
double sliderStep(double min, double max, bool isInt);
// Value formatted for the step (no trailing noise): 0.35, 1.2, 70.
std::string formatValue(double v, double step);

// Locale-independent number parse ("0.8"); `def` when not a number.
double parseNumber(const std::string& text, double def = 0);

// Effects that read the depth buffer (directly or through GI/AO shaders).
bool effectNeedsDepth(const std::string& name, const std::vector<std::string>& needs);

// Status strip depth / motion lines. mode: stats "mode" ("injector", "post",
// "gamescope" or "" when nothing runs). source: stats "depth_source" /
// "motion_source" (refrakt/provider.h names; "" = an older layer that does not
// report it).
struct DepthStatus {
    std::string source;  // "Engine (from the game)", "Estimated (AI model)", "—", ...
    bool ok = true;
    std::string detail;  // why not ok, plain language; or a short note
};
// Injector mode never blames "AI depth off": the depth there is the game's own;
// the model only stands in (labelled) while engine depth is missing.
DepthStatus depthStatus(const std::string& mode, const std::string& source, bool chainNeedsDepth,
                        bool depthServiceRunning, bool aiDepthOn, const std::vector<std::string>& warnings);
using MotionStatus = DepthStatus;
MotionStatus motionStatus(const std::string& mode, const std::string& source, bool chainNeedsMotion,
                          bool estimatedMotionOn);

// Which settings the panel shows. "inject" / "overlay" while a game runs (from
// stats "mode"), else the --mode override (tests), else "" = idle: everything
// is shown, labelled by mode.
std::string panelMode(const std::string& statsMode, bool live, const std::string& override_);
// Settings ids and the modes they belong to (the audit, single source for QML
// and tests): "ai_depth", "estimated_motion", "depth_model", "frame_lead", "upscale" are
// Overlay only; "engine_depth", "engine_motion" Inject only; the rest both.
bool settingVisible(const std::string& setting, const std::string& panelMode);

// "Overlay" / "Inject" / "" for a stats mode.
std::string modeTitle(const std::string& statsMode);

// ---- GPU capabilities (`refrakt gpu --json`, cli/refrakt.py gpu_capabilities) ----
// AI depth runs on ONNX Runtime's CUDA / TensorRT provider: NVIDIA only until a
// Vulkan inference backend exists (user decision 2026-12-14). Not known yet (CLI
// not answered / missing): everything is offered, nothing greyed out.
extern const char* const kAiDepthNvidiaOnly;  // "NVIDIA GPU required for now (Vulkan backend in progress)"
struct GpuCaps {
    bool known = false;
    std::string vendor;        // "nvidia", "amd", "intel", "none", ""
    bool aiDepth = true;       // AI depth (refraktd on a GPU provider)
    bool nvidia = true;        // NVIDIA GPU + driver: DLSS, NV low-latency sleep, Smooth Motion, Frame Warp
    std::string aiDepthReason, nvidiaReason;
};
// Same mock as the CLI's $REFRAKT_GPU_VENDOR: nvidia | amd | intel | none.
GpuCaps mockGpuCaps(const std::string& vendor);
// Effects that need NVIDIA hardware (NGX): dlss_dlaa, dlss5.
bool effectNvidiaOnly(const std::string& name);

// Whether an effect can be switched on here, and what the Look tab says.
// needsDepth: no output without depth; optionalDepth: effects.json optionalNeeds
// "depth" (runs without it). mode: panelMode() ("overlay", "inject", "" idle).
// Inject mode uses the game's depth, so AI depth never blocks there; idle
// blocks nothing (the look also serves Inject games) but says why.
struct EffectGate {
    bool blocked = false;  // switch disabled (it can still be switched off)
    std::string badge;     // short tag, "" = none
    std::string note;      // one-line explanation (tooltip / inline)
};
EffectGate effectGate(const std::string& name, bool needsDepth, bool optionalDepth, const std::string& mode,
                      const GpuCaps& caps);

// Panel settings that depend on the GPU: "ai_depth", "ai_fallback",
// "depth_model" (AI depth); "nv_sleep", "smooth_motion", "dlss5",
// "nvidia_files", "framewarp" (NVIDIA). Anything else is always available.
bool settingAvailable(const std::string& setting, const GpuCaps& caps);
// Why it is greyed out ("" when available).
std::string settingUnavailableText(const std::string& setting, const GpuCaps& caps);

}  // namespace refrakt::panel
