// SPDX-License-Identifier: MIT-0
// Pure-logic tests for refrakt-panel: INI editing and presets. No Qt, no display.
#include "../src/inidoc.h"
#include "../src/inject_logic.h"
#include "../src/latency_logic.h"
#include "../src/presets.h"
#include "../src/ui_logic.h"

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

using namespace refrakt::panel;

static int failures = 0;
#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                  \
        }                                                                \
    } while (0)

static const char* kIni =
    "; refrakt config\n"
    "[general]\n"
    "enabled = true\n"
    "order = auto            ; or manual\n"
    "chain = taa, sharpen, vignette\n"
    "fps_limit = 0\n"
    "\n"
    "[effect.sharpen]\n"
    "strength = 0.6\n";

int main() {
    std::setlocale(LC_ALL, "");  // like Qt does: numbers must not follow LC_NUMERIC
    {
        auto a = parseInjectCheck(0, "injection allowed (not on the blocklist)\nprofile: steam_440 (profiles/steam_440.ini)\n", "");
        CHECK(a.state == InjectCheck::Allowed && a.profile == "steam_440 (profiles/steam_440.ini)");
        auto b = parseInjectCheck(3, "", "refrakt: injection refused: exe hl2_linux is blocked\nrefrakt: this game is ...\n");
        CHECK(b.state == InjectCheck::Blocked && b.message == "exe hl2_linux is blocked");
        auto c = parseInjectCheck(3, "", "");
        CHECK(c.state == InjectCheck::Blocked && !c.message.empty());
        CHECK(parseInjectCheck(1, "", "boom").state == InjectCheck::Error);
    }
    IniDoc d(kIni);
    CHECK(d.text() == kIni);  // round trip is lossless
    CHECK(d.get("general", "order").value() == "auto");
    CHECK(d.get("general", "chain").value() == "taa, sharpen, vignette");
    CHECK(splitList(*d.get("general", "chain")).size() == 3);
    CHECK(d.getBool("general", "enabled", false));
    CHECK(!d.get("general", "nope"));

    d.set("general", "order", "manual");
    CHECK(d.get("general", "order").value() == "manual");
    CHECK(d.text().find("order = manual            ; or manual") != std::string::npos);

    d.set("general", "low_latency", "nv_sleep");  // appended inside [general], before blank line
    CHECK(d.text().find("fps_limit = 0\nlow_latency = nv_sleep\n\n[effect.sharpen]") != std::string::npos);

    d.set("effect.vignette", "radius", "0.8");
    CHECK(d.get("effect.vignette", "radius").value() == "0.8");
    CHECK(d.hasSection("effect.vignette"));

    CHECK(d.removeSection("effect.sharpen"));
    CHECK(!d.hasSection("effect.sharpen"));
    CHECK(d.get("effect.vignette", "radius").value() == "0.8");
    CHECK(d.remove("general", "fps_limit"));
    CHECK(!d.get("general", "fps_limit"));

    // empty doc
    IniDoc e;
    e.set("general", "enabled", "false");
    CHECK(e.text() == "[general]\nenabled = false\n");

    // presets
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / ("refrakt-panel-test-" + std::to_string(std::rand()));
    IniDoc cfg(kIni);
    cfg.set("general", "fps_limit", "141");
    CHECK(savePreset(cfg, "Crisp 1", dir.string()));
    CHECK(!savePreset(cfg, "../evil", dir.string()));
    CHECK(listPresets(dir.string()).size() == 1);

    IniDoc other("[general]\nenabled = false\norder = manual\nchain = bloom\nfps_limit = 60\n"
                 "[effect.bloom]\nintensity = 2\n");
    auto p = loadPreset("Crisp 1", dir.string());
    CHECK(p.has_value());
    applyPreset(other, *p);
    CHECK(other.get("general", "chain").value() == "taa, sharpen, vignette");
    CHECK(other.get("general", "order").value() == "auto");
    CHECK(other.get("general", "fps_limit").value() == "60");   // runtime settings untouched
    CHECK(other.get("general", "enabled").value() == "false");
    CHECK(!other.hasSection("effect.bloom"));
    CHECK(other.get("effect.sharpen", "strength").value() == "0.6");
    CHECK(deletePreset("Crisp 1", dir.string()));
    fs::remove_all(dir);

    CHECK(validPresetName("a-b_c.d 1"));
    CHECK(!validPresetName(".hidden"));
    CHECK(!validPresetName("a/b"));

    // latency section: plain choices <-> refrakt.ini
    {
        IniDoc e("[general]\nenabled = true\n");
        LatencySettings l = readLatency(e);
        CHECK(l.choice == LatencyChoice::Auto && l.capFps == 60 && l.leadUs == 6000 && !l.smoothMotion);
        l.choice = LatencyChoice::Cap;
        l.capFps = 141;
        writeLatency(e, l);
        CHECK(e.get("general", "low_latency").value() == "limiter");
        CHECK(e.get("general", "fps_limit").value() == "141");
        CHECK(e.get("general", "nested_vblank_lead_us").value() == "6000");
        l.choice = LatencyChoice::Off;
        writeLatency(e, l);
        CHECK(e.get("general", "fps_limit").value() == "0");      // off really is off
        CHECK(readLatency(e).capFps == 141);                       // ...but the cap is remembered
        CHECK(readLatency(e).choice == LatencyChoice::Off);
        l.choice = LatencyChoice::Lowest;
        l.leadUs = 3000;
        l.smoothMotion = true;
        writeLatency(e, l);
        CHECK(e.get("general", "low_latency").value() == "nv_sleep");
        CHECK(e.get("general", "nested_vblank_lead_us").value() == "3000");
        CHECK(e.get("general", "smooth_motion").value() == "true");
        LatencySettings r = readLatency(e);
        CHECK(r.choice == LatencyChoice::Lowest && r.leadUs == 3000 && r.smoothMotion);
        // legacy files: off + fps_limit > 0 is a cap in the layer, show it as one
        LatencySettings a;  // Automatic writes auto and no cap
        writeLatency(e, a);
        CHECK(e.get("general", "low_latency").value() == "auto" && readLatency(e).choice == LatencyChoice::Auto);
        CHECK(readLatency(IniDoc("[general]\nlow_latency = auto\nfps_limit = 90\n")).choice == LatencyChoice::Cap);
        IniDoc legacy("[general]\nlow_latency = off\nfps_limit = 90\nnested_vblank_lead_us = 0\n");
        CHECK(readLatency(legacy).choice == LatencyChoice::Cap && readLatency(legacy).capFps == 90);
        CHECK(readLatency(legacy).leadUs == 0);
        CHECK(latencyModeText("post").find("gamescope") != std::string::npos);
        CHECK(latencyModeText("injector").find("game itself") != std::string::npos);
        CHECK(latencyModeText("gamescope").find("frame lead") != std::string::npos);
        CHECK(latencyModeText("").find("No game running") != std::string::npos);
    }

    // v2 plain-language helpers
    {
        CHECK(effectInfo("refrakt_gtao").title == "Ambient occlusion");
        CHECK(effectInfo("refrakt_gtao").category == Category::Lighting);
        CHECK(effectInfo("refrakt_ssgi").title == "AO + GI (refrakt)");
        CHECK(effectInfo("refrakt_ssgi").category == Category::Lighting);
        CHECK(effectNeedsDepth("refrakt_ssgi", {}));
        CHECK(effectInfo("debug_depth").advanced);
        EffectInfo gi = effectInfo("fx:crcgi/CRCGI_v3.fx:CRCGI_v3");
        CHECK(gi.category == Category::Lighting && gi.title.find("CRCGI") != std::string::npos);
        EffectInfo rs = effectInfo("fx:SMAA.fx:SMAA");
        CHECK(rs.category == Category::ReShade && rs.title == "SMAA (ReShade)");
        CHECK(effectInfo("my_effect").title == "My effect");
        CHECK(categoryTitle(Category::Color) == "Colour & tone");

        const char* preset =
            // REUSE-IgnoreStart
            "; SPDX-License-Identifier: MIT-0\n"
            // REUSE-IgnoreEnd
            "; refrakt preset \"Natural\": the default look. Subtle contact shadows (AO),\n"
            "; gentle sharpening.\n"
            ";\n"
            "; Cost (GPU, RTX 5060 Ti, 2026-12-09): 1080p 0.8 ms, 4K 1.9 ms.\n"
            "[general]\n"
            "order = auto\n"
            "chain = refrakt_gtao, sharpen , vignette\n";
        PresetSummary s = summarizePreset(preset);
        CHECK(s.cost1080 == 0.8 && s.cost4k == 1.9);
        CHECK(s.description == "The default look. Subtle contact shadows (AO), gentle sharpening.");
        CHECK(s.chain.size() == 3 && s.chain[1] == "sharpen");
        CHECK(s.needsDepth);
        PresetSummary none = summarizePreset("[general]\nchain = sharpen\n");
        CHECK(none.cost1080 < 0 && none.description.empty() && !none.needsDepth);
        CHECK(costLabel(0.8) == "≈0.8 ms" && costLabel(-1).empty());

        CHECK(sliderStep(0, 1, false) == 0.01);
        CHECK(sliderStep(30, 120, false) == 1);
        CHECK(sliderStep(0, 48, false) == 0.5);
        CHECK(sliderStep(0, 63, true) == 1);
        CHECK(formatValue(0.35, 0.01) == "0.35");
        CHECK(formatValue(70, 1) == "70");
        CHECK(formatValue(1.2000001, 0.01) == "1.2");
        CHECK(parseNumber("0.8") == 0.8 && parseNumber(" 12") == 12 && parseNumber("x", 3) == 3);

        CHECK(modeTitle("injector") == "Inject" && modeTitle("gamescope") == "Overlay" && modeTitle("").empty());
        // injector + engine depth: never "AI depth off", whatever the switch and warnings say
        DepthStatus d = depthStatus("injector", "engine", true, false, false,
                                    {"fog_depth: skipped, needs depth (AI depth off)"});
        CHECK(d.ok && d.source.find("Engine") == 0 && d.detail.find("AI") == std::string::npos);
        d = depthStatus("injector", "", true, false, true, {});  // older layer without depth_source
        CHECK(d.ok && d.source.find("Engine") == 0);
        d = depthStatus("injector", "model-calibrated", true, true, true, {});
        CHECK(!d.ok && d.source.find("AI fallback") == 0);
        d = depthStatus("injector", "model", true, true, true, {});
        CHECK(!d.ok && d.source == "AI fallback");
        d = depthStatus("injector", "none", true, false, false, {"fog_depth: skipped, no engine depth yet (AI fallback off)"});
        CHECK(!d.ok && d.source.find("Engine depth not found") == 0 && d.detail.find("AI depth is off") == std::string::npos);
        CHECK(depthStatus("injector", "none", false, false, false, {}).ok);
        // post: the AI switch and refraktd decide
        d = depthStatus("post", "model", true, false, true, {});
        CHECK(!d.ok && d.detail.find("refraktd") != std::string::npos);
        d = depthStatus("post", "none", true, true, false, {});
        CHECK(!d.ok && d.detail.find("AI depth is off") == 0);
        d = depthStatus("post", "", false, false, true, {});
        CHECK(d.ok);
        d = depthStatus("gamescope", "model", true, true, true, {"depth: model too slow"});
        CHECK(!d.ok && d.detail == "depth: model too slow");
        CHECK(depthStatus("", "", true, true, true, {}).source == "—");

        MotionStatus m = motionStatus("injector", "engine", true, false);
        CHECK(m.ok && m.source.find("Engine") == 0);
        m = motionStatus("injector", "nvof", true, true);
        CHECK(m.ok && m.source.find("Estimated") == 0 && m.detail.find("no engine motion") != std::string::npos);
        m = motionStatus("injector", "", true, false);
        CHECK(!m.ok && m.source == "Off");
        m = motionStatus("post", "compute", true, true);
        CHECK(m.ok && m.source == "Estimated (optical flow)");
        CHECK(motionStatus("post", "", false, false).ok);
        CHECK(motionStatus("", "", true, true).source == "—");

        // which settings each mode shows (the audit)
        CHECK(panelMode("injector", true, "") == "inject" && panelMode("gamescope", true, "inject") == "overlay");
        CHECK(panelMode("", false, "inject") == "inject" && panelMode("injector", false, "").empty());
        for (const char* k : {"ai_depth", "estimated_motion", "depth_model", "frame_lead", "upscale"}) {
            CHECK(!settingVisible(k, "inject"));
            CHECK(settingVisible(k, "overlay"));
            CHECK(settingVisible(k, ""));
        }
        for (const char* k : {"engine_depth", "engine_motion"}) {
            CHECK(settingVisible(k, "inject"));
            CHECK(!settingVisible(k, "overlay"));
        }
        for (const char* k : {"latency", "smooth_motion", "dlss5", "shaders"})
            CHECK(settingVisible(k, "inject") && settingVisible(k, "overlay"));
    }

    {   // GPU gate: AI depth NVIDIA-only for now; NVIDIA features (mocked NVIDIA / AMD / none / unknown)
        const GpuCaps nv = mockGpuCaps("nvidia"), amd = mockGpuCaps("amd"), none = mockGpuCaps("none");
        const GpuCaps unknown;  // CLI not answered: nothing greyed out
        CHECK(nv.aiDepth && nv.nvidia && !amd.aiDepth && !amd.nvidia && !none.aiDepth && none.vendor == "none");
        CHECK(!unknown.known && unknown.aiDepth && unknown.nvidia);
        for (const char* m : {"overlay", "inject", ""}) {
            CHECK(!effectGate("ssao", true, false, m, nv).blocked && effectGate("ssao", true, false, m, nv).badge.empty());
            CHECK(!effectGate("ssao", true, false, m, unknown).blocked);
            CHECK(!effectGate("dlss_dlaa", false, true, m, nv).blocked);
            CHECK(effectGate("dlss_dlaa", false, true, m, amd).blocked);  // NVIDIA-only in every mode
            CHECK(effectGate("dlss5", false, false, m, none).blocked);
            CHECK(!effectGate("vignette", false, false, m, amd).blocked && effectGate("vignette", false, false, m, amd).badge.empty());
        }
        // post (overlay) mode: depth effects disabled with the reason; optional depth runs without
        EffectGate g = effectGate("refrakt_gtao", true, false, "overlay", amd);
        CHECK(g.blocked && g.badge == "needs AI depth");
        CHECK(g.note == "Needs AI depth: NVIDIA GPU required for now (Vulkan backend in progress).");
        g = effectGate("sharpen", false, true, "overlay", amd);
        CHECK(!g.blocked && g.badge == "runs without depth" && g.note.find("Runs without depth") == 0);
        // injector: engine depth, everything available on every vendor
        g = effectGate("refrakt_gtao", true, false, "inject", amd);
        CHECK(!g.blocked && g.badge.empty());
        CHECK(effectGate("sharpen", false, true, "inject", none).badge.empty());
        // idle: not blocked (the look serves Inject games too) but labelled
        g = effectGate("ssao", true, false, "", amd);
        CHECK(!g.blocked && g.badge == "Inject mode only" && g.note.find("game's own depth") != std::string::npos);
        // NVIDIA GPU without the ONNX Runtime GPU provider: the real reason, NVIDIA features stay
        GpuCaps noOrt = nv;
        noOrt.aiDepth = false;
        noOrt.aiDepthReason = "no ONNX Runtime with the CUDA provider (re-run install.sh)";
        CHECK(effectGate("ssao", true, false, "overlay", noOrt).note.find("ONNX Runtime") != std::string::npos);
        CHECK(!effectGate("dlss_dlaa", false, true, "overlay", noOrt).blocked);
        CHECK(!settingAvailable("depth_model", noOrt) && settingAvailable("nv_sleep", noOrt));
        // settings
        for (const char* k : {"ai_depth", "ai_fallback", "depth_model", "nv_sleep", "smooth_motion", "dlss5", "nvidia_files", "framewarp"}) {
            CHECK(settingAvailable(k, nv) && settingAvailable(k, unknown) && settingUnavailableText(k, nv).empty());
            CHECK(!settingAvailable(k, amd) && !settingAvailable(k, none) && !settingUnavailableText(k, amd).empty());
        }
        for (const char* k : {"latency", "frame_lead", "upscale", "shaders", "engine_depth"})
            CHECK(settingAvailable(k, amd) && settingAvailable(k, none));
        CHECK(settingUnavailableText("ai_depth", amd) ==
              "AI depth unavailable: NVIDIA GPU required for now (Vulkan backend in progress).");
        CHECK(settingUnavailableText("nv_sleep", amd).find("queue limiter") != std::string::npos);
    }

    {   // preset availability (rule owned by `refrakt preset list --json --all`)
        PresetAvailability a;
        CHECK(presetVisible(a, "Film", ""));  // CLI not run yet: everything shown
        a.known = true;
        a.missing["Film"] = {"fx:author/x.fx:X"};
        a.missing["Natural"] = {};
        CHECK(!presetVisible(a, "Film", "Natural"));
        CHECK(presetVisible(a, "Film", "Film"));  // the active look stays
        CHECK(presetVisible(a, "Natural", ""));
        CHECK(presetVisible(a, "MyNew", ""));  // unknown to the CLI (just saved): shown
    }

    if (failures) std::fprintf(stderr, "%d failure(s)\n", failures);
    else std::puts("ok");
    return failures ? 1 : 0;
}
