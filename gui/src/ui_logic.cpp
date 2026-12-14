// SPDX-License-Identifier: MIT-0
#include "ui_logic.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <regex>
#include <sstream>

namespace refrakt::panel {

const std::vector<Category>& allCategories() {
    static const std::vector<Category> c = {Category::Lighting, Category::Color,   Category::Detail,
                                            Category::Lens,     Category::Temporal, Category::Ai,
                                            Category::ReShade,  Category::Tools};
    return c;
}

std::string categoryTitle(Category c) {
    switch (c) {
    case Category::Lighting: return "Lighting & shadows";
    case Category::Color: return "Colour & tone";
    case Category::Detail: return "Detail & sharpness";
    case Category::Lens: return "Lens & camera";
    case Category::Temporal: return "Anti-aliasing & stability";
    case Category::Ai: return "AI";
    case Category::ReShade: return "ReShade shaders";
    case Category::Tools: return "Tools & debug";
    }
    return "Other";
}

namespace {

struct Known {
    const char* title;
    Category cat;
    const char* desc;
    bool advanced;
};

const std::map<std::string, Known>& knownEffects() {
    using C = Category;
    static const std::map<std::string, Known> m = {
        {"refrakt_gtao", {"Ambient occlusion", C::Lighting, "Soft contact shadows in corners and creases; makes objects sit in the scene.", false}},
        {"refrakt_ssgi", {"AO + GI (refrakt)", C::Lighting, "Contact shadows plus optional bounced light from nearby surfaces, tuned for estimated depth. Do not combine with other AO or GI.", false}},
        {"refrakt_ssr", {"Reflections (refrakt)", C::Lighting, "Screen-space reflections on floors and glossy surfaces (AMD FidelityFX SSSR). Works with estimated depth; misses fade back to the picture.", false}},
        {"ssao", {"Ambient occlusion (classic)", C::Lighting, "Older, cheaper contact shadows. Do not combine with Ambient occlusion.", false}},
        {"fog_depth", {"Distance haze", C::Lighting, "Adds atmospheric haze that grows with distance.", false}},
        {"tonemap", {"Tone mapping", C::Color, "Rolls off bright highlights like film instead of clipping them.", false}},
        {"auto_exposure", {"Auto exposure", C::Color, "Eye adaptation: dark scenes open up, bright ones calm down, smoothly over time.", false}},
        {"local_tonemap", {"Local tone mapping", C::Color, "High dynamic range look: lifts shadows, recovers highlights, keeps detail.", false}},
        {"color_grade", {"Colour grade", C::Color, "Contrast, saturation, vibrance and warmth.", false}},
        {"lut", {"Colour lookup (LUT)", C::Color, "Applies a colour lookup table for a fixed film or game look.", false}},
        {"sharpen", {"Sharpen", C::Detail, "Restores fine detail without bright halos (contrast-adaptive).", false}},
        {"clarity", {"Clarity", C::Detail, "Local contrast: shapes stand out in flat or hazy scenes.", false}},
        {"bloom_lite", {"Glow (light)", C::Lens, "A soft glow around bright lights. Cheap.", false}},
        {"bloom", {"Glow", C::Lens, "Wide, multi-level glow around bright lights.", false}},
        {"dof", {"Depth of field", C::Lens, "Blurs what is far from the focus point, like a camera lens.", false}},
        {"vignette", {"Vignette", C::Lens, "Darkens the corners to draw the eye to the centre.", false}},
        {"lens_distortion", {"Lens distortion", C::Lens, "Wide-angle barrel bulge with optional colour fringing at the edges.", false}},
        {"chromatic_aberration", {"Lens fringing", C::Lens, "Coloured edges towards the corners, like a cheap lens.", false}},
        {"film_grain", {"Film grain", C::Lens, "Fine animated grain; hides banding.", false}},
        {"toon", {"Cartoon", C::Color, "Flat brightness bands, vivid colours and inked edges (from Photon).", false}},
        {"outline", {"Ink outlines", C::Detail, "Comic-style lines around objects, from the depth map (from Photon).", false}},
        {"taa", {"Temporal anti-aliasing", C::Temporal, "Smooths jagged edges using previous frames.", false}},
        {"accumulate", {"Temporal accumulation", C::Temporal, "FSR2-style accumulation for a cleaner, stabler image.", false}},
        {"stabilize", {"Shimmer reduction", C::Temporal, "Calms flickering fine detail between frames.", false}},
        {"dlss_dlaa", {"DLAA (experimental)", C::Temporal, "NVIDIA DLSS anti-aliasing at native resolution. RTX only.", false}},
        {"dlss5", {"DLSS5 neural rendering", C::Ai, "NVIDIA neural rendering through your own DLSS5 helper. RTX only.", false}},
        {"late_warp", {"Late warp", C::Tools, "Shifts the image with your latest mouse motion to feel more responsive.", false}},
        {"split_view", {"Before / after split", C::Tools, "Shows the original picture on one side to compare.", true}},
        {"debug_depth", {"Show depth", C::Tools, "Picture-in-picture view of the depth refrakt sees.", true}},
        {"debug_depth_align", {"Show depth edges", C::Tools, "Draws the depth edges on the picture to check they sit on the objects.", true}},
        {"debug_motion", {"Show motion", C::Tools, "Picture-in-picture view of the motion vectors.", true}},
        {"debug_hud_mask", {"Show HUD mask", C::Tools, "Shows which pixels refrakt treats as HUD.", true}},
        {"debug_confidence", {"Show motion confidence", C::Tools, "Shows how much the motion vectors are trusted.", true}},
        {"debug_tint", {"Test tint", C::Tools, "Tints the picture to prove refrakt is running.", true}},
        {"passthrough", {"Passthrough", C::Tools, "Does nothing; for testing.", true}},
    };
    return m;
}

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string prettify(std::string s) {
    for (auto& c : s)
        if (c == '_' || c == '-') c = ' ';
    if (!s.empty()) s[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
    return s;
}

// snprintf honours LC_NUMERIC (Qt sets the user's locale, e.g. "0,8"): INI
// values and labels always use '.'.
std::string dotted(std::string s) {
    std::replace(s.begin(), s.end(), ',', '.');
    return s;
}

}  // namespace

double parseNumber(const std::string& text, double def) {
    size_t b = text.find_first_not_of(" \t");
    if (b == std::string::npos) return def;
    const char* first = text.data() + b;
    if (*first == '+') ++first;
    double v = def;
    auto r = std::from_chars(first, text.data() + text.size(), v);
    return r.ec == std::errc() ? v : def;
}

EffectInfo effectInfo(const std::string& name) {
    EffectInfo i;
    auto& m = knownEffects();
    if (auto it = m.find(name); it != m.end()) {
        i.title = it->second.title;
        i.category = it->second.cat;
        i.description = it->second.desc;
        i.advanced = it->second.advanced;
        return i;
    }
    if (name.rfind("fx:", 0) == 0) {
        // fx:<dir/File.fx>:<Technique>
        std::string rest = name.substr(3);
        std::string tech = rest.substr(rest.rfind(':') == std::string::npos ? 0 : rest.rfind(':') + 1);
        std::string l = lower(rest);
        i.category = Category::ReShade;
        i.title = tech + " (ReShade)";
        i.description = "ReShade shader " + rest + ".";
        if (l.find("crcgi") != std::string::npos) {
            i.title = "Global illumination (CRCGI)";
            i.category = Category::Lighting;
            i.description = "Bounced light and sky light (ReShade CRCGI). Expensive.";
        }
        return i;
    }
    i.title = prettify(name);
    i.category = Category::Tools;
    i.description = "No description (not in effects.json).";
    return i;
}

PresetSummary summarizePreset(const std::string& text) {
    PresetSummary s;
    std::istringstream in(text);
    std::string line, header;
    bool inHeader = true;
    std::string section;
    while (std::getline(in, line)) {
        std::string t = line;
        while (!t.empty() && (t.back() == '\r' || t.back() == ' ')) t.pop_back();
        size_t b = t.find_first_not_of(" \t");
        t = b == std::string::npos ? std::string() : t.substr(b);
        if (t.empty()) continue;
        if (t[0] == ';' || t[0] == '#') {
            if (inHeader) {
                std::string c = t.substr(1);
                if (!c.empty() && c[0] == ' ') c.erase(0, 1);
                if (c.rfind("SPDX-", 0) == 0) continue;
                header += c + " ";
            }
            continue;
        }
        inHeader = false;
        if (t[0] == '[') {
            section = t.substr(1, t.find(']') == std::string::npos ? std::string::npos : t.find(']') - 1);
            continue;
        }
        if (section == "general") {
            size_t eq = t.find('=');
            if (eq != std::string::npos) {
                std::string k = t.substr(0, eq);
                while (!k.empty() && k.back() == ' ') k.pop_back();
                if (k == "chain") {
                    std::string v = t.substr(eq + 1);
                    size_t sc = v.find(" ;");
                    if (sc != std::string::npos) v = v.substr(0, sc);
                    std::string cur;
                    for (char ch : v + ",") {
                        if (ch == ',') {
                            size_t a = cur.find_first_not_of(" \t");
                            if (a != std::string::npos) {
                                size_t e = cur.find_last_not_of(" \t");
                                s.chain.push_back(cur.substr(a, e - a + 1));
                            }
                            cur.clear();
                        } else {
                            cur += ch;
                        }
                    }
                }
            }
        }
    }
    // description: after `refrakt preset "Name"` (optionally "(tag)") and ':'
    static const std::regex nameRe(R"(refrakt preset\s+"[^"]*"[^:]*:\s*)");
    std::smatch m;
    std::string d;
    if (std::regex_search(header, m, nameRe)) d = header.substr(m.position(0) + m.length(0));
    else d = header;
    // first sentence: up to ". " or "; " (keep it short)
    size_t end = std::string::npos;
    for (size_t i = 0; i + 1 < d.size(); ++i)
        if (d[i] == '.' && d[i + 1] == ' ' && !(i > 0 && std::isdigit(static_cast<unsigned char>(d[i - 1])))) {
            end = i + 1;
            break;
        }
    if (end != std::string::npos && end < 40) {  // short first sentence: add the next one
        for (size_t i = end + 1; i + 1 < d.size(); ++i)
            if (d[i] == '.' && d[i + 1] == ' ' && !std::isdigit(static_cast<unsigned char>(d[i - 1]))) {
                end = i + 1;
                break;
            }
    }
    if (end != std::string::npos) d = d.substr(0, end);
    if (!d.empty()) d[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(d[0])));
    while (!d.empty() && d.back() == ' ') d.pop_back();
    if (d.size() > 160) d = d.substr(0, 157) + "...";
    s.description = d;

    static const std::regex c1080(R"(1080p\s+([0-9]+(?:\.[0-9]+)?)\s*ms)");
    static const std::regex c4k(R"(4K\s+([0-9]+(?:\.[0-9]+)?)\s*ms)");
    if (std::regex_search(header, m, c1080)) s.cost1080 = parseNumber(m[1].str());
    if (std::regex_search(header, m, c4k)) s.cost4k = parseNumber(m[1].str());
    for (const auto& e : s.chain)
        if (effectNeedsDepth(e, {})) s.needsDepth = true;
    return s;
}

std::string costLabel(double ms) {
    if (ms < 0) return "";
    char buf[32];
    if (ms < 1.0) std::snprintf(buf, sizeof buf, "≈%.1f ms", std::max(ms, 0.1));
    else std::snprintf(buf, sizeof buf, "≈%.1f ms", ms);
    return dotted(buf);
}

bool presetVisible(const PresetAvailability& a, const std::string& name, const std::string& current) {
    if (!a.known || name == current) return true;
    auto it = a.missing.find(name);
    return it == a.missing.end() || it->second.empty();  // unknown to the CLI: shown
}

double sliderStep(double min, double max, bool isInt) {
    if (isInt) return 1;
    double range = max - min;
    if (!(range > 0)) return 0.01;
    double raw = range / 100.0;
    double p = std::pow(10.0, std::floor(std::log10(raw)));
    double f = raw / p;
    double nice = f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10;
    return nice * p;
}

std::string formatValue(double v, double step) {
    int dec = 0;
    if (step > 0 && step < 1) dec = static_cast<int>(std::ceil(-std::log10(step) - 1e-9));
    dec = std::clamp(dec, 0, 4);
    char buf[48];
    std::snprintf(buf, sizeof buf, "%.*f", dec, v);
    std::string s = dotted(buf);
    if (s == "-0") s = "0";
    if (s.find('.') != std::string::npos) {
        while (s.back() == '0') s.pop_back();
        if (s.back() == '.') s.pop_back();
        if (s == "-0") s = "0";
    }
    return s;
}

bool effectNeedsDepth(const std::string& name, const std::vector<std::string>& needs) {
    for (const auto& n : needs)
        if (n == "depth") return true;
    static const char* depthy[] = {"refrakt_gtao", "refrakt_ssgi", "refrakt_ssr", "ssao", "fog_depth", "dof", "debug_depth"};
    for (const char* d : depthy)
        if (name == d) return true;
    std::string l = lower(name);
    return l.rfind("fx:", 0) == 0 &&
           (l.find("crcgi") != std::string::npos || l.find("mxao") != std::string::npos ||
            l.find("rtgi") != std::string::npos || l.find("ssao") != std::string::npos);
}

std::string modeTitle(const std::string& m) {
    if (m == "injector") return "Inject";
    if (m == "post" || m == "gamescope") return "Overlay";
    return "";
}

namespace {
bool injector(const std::string& m) { return m == "injector"; }
}  // namespace

DepthStatus depthStatus(const std::string& mode, const std::string& source, bool chainNeedsDepth,
                        bool depthServiceRunning, bool aiDepthOn, const std::vector<std::string>& warnings) {
    DepthStatus d;
    if (mode.empty()) {
        d.source = "—";
        d.ok = true;
        d.detail = "no game running";
        return d;
    }
    // Warnings about depth, minus those that only concern the estimated (AI) depth
    // when the game's own depth is what runs.
    std::string warn;
    for (const auto& w : warnings) {
        const std::string l = lower(w);
        if (l.find("depth") == std::string::npos) continue;
        if (injector(mode) && l.find("ai depth") != std::string::npos) continue;
        warn = w;
        break;
    }
    if (injector(mode)) {
        if (source == "engine" || source.empty()) {  // "" = older layer: engine depth is all it reports
            d.source = "Engine (from the game)";
            d.ok = source == "engine" || warn.empty();
            d.detail = d.ok ? "the game's depth buffer" : warn;
        } else if (source == "model-calibrated") {
            d.source = "AI fallback (game scale)";
            d.ok = false;
            d.detail = "engine depth is missing here; AI depth mapped to the game's depth scale stands in";
        } else if (source == "model") {
            d.source = "AI fallback";
            d.ok = false;
            d.detail = "no engine depth found in this game; AI depth stands in (softer)";
        } else if (!chainNeedsDepth) {
            d.source = "Engine (from the game)";
            d.ok = true;
            d.detail = "not needed by this look";
        } else {
            d.source = "Engine depth not found yet";
            d.ok = false;
            d.detail = aiDepthOn ? "no engine depth yet; AI depth stands in if it stays missing"
                                 : "no engine depth yet; depth effects wait for it";
        }
        return d;
    }
    d.source = "Estimated (AI model)";
    if (!chainNeedsDepth) {
        d.ok = true;
        d.detail = "not needed by this look";
    } else if (!aiDepthOn) {
        d.source = "Off";
        d.ok = false;
        d.detail = "AI depth is off: shadows, haze and focus effects are skipped";
    } else if (!depthServiceRunning) {
        d.ok = false;
        d.detail = "depth service (refraktd) is not running: shadows, haze and focus effects are skipped";
    } else {
        d.ok = warn.empty();
        d.detail = warn.empty() ? "refraktd running" : warn;
    }
    return d;
}

MotionStatus motionStatus(const std::string& mode, const std::string& source, bool chainNeedsMotion,
                          bool estimatedMotionOn) {
    MotionStatus m;
    if (mode.empty()) {
        m.source = "—";
        m.detail = "no game running";
        return m;
    }
    const bool inj = injector(mode);
    if (source == "engine") {
        m.source = "Engine (camera reprojection)";
        m.detail = "from the game's depth and camera; estimated only on moving objects";
        return m;
    }
    if (source == "compute" || source == "nvof" || source == "nvof-same-frame" || source == "unknown") {
        m.source = source == "compute" ? "Estimated (optical flow)"
                 : source == "unknown" ? "Estimated"
                                       : "Estimated (NVIDIA optical flow)";
        m.detail = inj ? "this game gives no engine motion; estimated from the picture" : "estimated from the picture";
        return m;
    }
    if (!chainNeedsMotion) {
        m.source = "Not needed";
        m.detail = "not needed by this look";
        return m;
    }
    if (!estimatedMotionOn) {
        m.source = "Off";
        m.ok = false;
        m.detail = inj ? "this game gives no engine motion and estimated motion is off: motion effects are skipped"
                       : "estimated motion is off: motion effects are skipped";
        return m;
    }
    m.source = "Starting…";
    m.detail = "waiting for the motion provider";
    return m;
}

std::string panelMode(const std::string& statsMode, bool live, const std::string& override_) {
    if (live) {
        if (statsMode == "injector") return "inject";
        if (statsMode == "post" || statsMode == "gamescope") return "overlay";
    }
    if (override_ == "inject" || override_ == "overlay") return override_;
    return "";
}

bool settingVisible(const std::string& setting, const std::string& mode) {
    if (mode.empty()) return true;
    static const char* overlayOnly[] = {"ai_depth", "estimated_motion", "depth_model", "frame_lead", "upscale"};
    static const char* injectOnly[] = {"engine_depth", "engine_motion"};
    for (const char* s : overlayOnly)
        if (setting == s) return mode == "overlay";
    for (const char* s : injectOnly)
        if (setting == s) return mode == "inject";
    return true;
}

// ---- GPU capabilities ------------------------------------------------------------

const char* const kAiDepthNoGpu = "needs a Vulkan 1.3 GPU with fp16 compute (or NVIDIA with CUDA)";
const char* const kAiDepthVulkanExperimental = "AI depth via Vulkan (experimental on AMD/Intel: untested hardware)";

GpuCaps mockGpuCaps(const std::string& vendorSpec) {
    GpuCaps c;
    c.known = true;
    const auto colon = vendorSpec.find(':');
    const std::string vendor = vendorSpec.substr(0, colon);
    const std::string vk = colon == std::string::npos ? "" : vendorSpec.substr(colon + 1);
    c.vendor = vendor.empty() ? "none" : vendor;
    c.nvidia = c.aiDepth = c.vendor == "nvidia";
    c.aiDepthReason = c.aiDepth ? "NVIDIA driver (mock), ONNX Runtime cuda" : kAiDepthNoGpu;
    if (!c.nvidia && vk == "coopmat") {
        c.aiDepth = true;
        c.aiDepthExperimental = true;
        c.aiDepthReason = kAiDepthVulkanExperimental;
    } else if (!c.nvidia && vk == "fma") {
        c.aiDepthSlow = true;
        c.aiDepthExperimental = true;
        c.aiDepthMs = 22;
        c.aiDepthReason = "available (slow): this GPU has no cooperative matrix, so AI depth runs on the plain Vulkan "
                          "path (~22 ms per frame); off by default, `systemctl --user enable --now refraktd` turns it on";
    }
    c.nvidiaReason = c.nvidia ? "NVIDIA driver (mock)" : "NVIDIA GPU required";
    c.dlss5 = c.nvidia;
    return c;
}

bool effectNvidiaOnly(const std::string& name) { return name == "dlss_dlaa" || name == "dlss5"; }

// Why AI depth is missing: the CLI's reason (it knows the machine), else the generic one.
static std::string aiWhy(const GpuCaps& c) { return !c.aiDepthReason.empty() ? c.aiDepthReason : kAiDepthNoGpu; }

std::string aiDepthNote(const GpuCaps& caps) {
    if (caps.aiDepthSlow) {
        std::string t = "AI depth available (slow): this GPU has no cooperative matrix";
        if (caps.aiDepthMs > 0) t += ", ~" + std::to_string(int(caps.aiDepthMs + 0.5)) + " ms per frame";
        return t + ". Off by default: `systemctl --user enable --now refraktd` turns it on.";
    }
    if (caps.aiDepth && caps.aiDepthExperimental) return kAiDepthVulkanExperimental;
    return "";
}

EffectGate effectGate(const std::string& name, bool needsDepth, bool optionalDepth, const std::string& mode,
                      const GpuCaps& caps) {
    EffectGate g;
    if (effectNvidiaOnly(name) && !caps.nvidia) {
        g.blocked = true;
        g.badge = "NVIDIA only";
        g.note = "Needs an NVIDIA RTX GPU (DLSS): not available on this GPU.";
        return g;
    }
    if (caps.aiDepth || mode == "inject") return g;
    if (needsDepth) {
        if (mode == "overlay") {
            g.blocked = true;
            g.badge = "needs AI depth";
            g.note = std::string("Needs AI depth: ") + aiWhy(caps) + ".";
        } else {
            g.badge = "Inject mode only";
            g.note = std::string("Overlay mode needs AI depth: ") + aiWhy(caps) +
                     ". Inject mode uses the game's own depth.";
        }
    } else if (optionalDepth) {
        g.badge = "runs without depth";
        g.note = std::string("Runs without depth in Overlay mode (AI depth: ") + aiWhy(caps) + ").";
    }
    return g;
}

static bool aiDepthSetting(const std::string& s) { return s == "ai_depth" || s == "ai_fallback" || s == "depth_model"; }
static bool nvidiaSetting(const std::string& s) {
    return s == "nv_sleep" || s == "smooth_motion" || s == "dlss5" || s == "nvidia_files" || s == "framewarp";
}

bool settingAvailable(const std::string& setting, const GpuCaps& caps) {
    // the model choice is only a setting: allowed for the slow path too (never starts refraktd)
    if (setting == "depth_model") return caps.aiDepth || caps.aiDepthSlow;
    if (aiDepthSetting(setting)) return caps.aiDepth;
    if (nvidiaSetting(setting)) return caps.nvidia;
    return true;
}

std::string settingUnavailableText(const std::string& setting, const GpuCaps& caps) {
    if (settingAvailable(setting, caps)) return "";
    if (aiDepthSetting(setting))  // an NVIDIA GPU without the runtime gets the real reason
        return "AI depth unavailable: " + aiWhy(caps) + ".";
    if (setting == "nv_sleep")
        return "NVIDIA GPU only. Automatic uses refrakt's own queue limiter instead.";
    if (setting == "smooth_motion") return "NVIDIA driver feature: needs an NVIDIA GPU.";
    return "Needs an NVIDIA GPU: not available on this GPU.";
}

bool moveEnabledTo(std::vector<OrderRow>& rows, const std::string& name, int index) {
    std::vector<std::string> en;
    std::vector<size_t> slots;
    for (size_t i = 0; i < rows.size(); ++i)
        if (rows[i].enabled) {
            en.push_back(rows[i].name);
            slots.push_back(i);
        }
    auto it = std::find(en.begin(), en.end(), name);
    if (it == en.end()) return false;
    const int from = static_cast<int>(it - en.begin());
    const int to = std::clamp(index, 0, static_cast<int>(en.size()) - 1);
    if (from == to) return false;
    en.erase(it);
    en.insert(en.begin() + to, name);
    for (size_t k = 0; k < slots.size(); ++k) rows[slots[k]].name = en[k];
    return true;
}

std::string orderWarningSubject(const std::string& warning, const std::vector<std::string>& names) {
    std::string best;
    for (const auto& n : names) {
        if (n.empty() || n.size() <= best.size() || warning.size() <= n.size()) continue;
        if (warning.compare(0, n.size(), n) != 0) continue;
        const char c = warning[n.size()];
        if (c == ' ' || c == ':') best = n;
    }
    return best;
}

}  // namespace refrakt::panel
