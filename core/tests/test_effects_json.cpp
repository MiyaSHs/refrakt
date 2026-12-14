// SPDX-License-Identifier: MIT-0
#include "check.h"
#include "json.h"

#include <refrakt/chain.h>
#include <refrakt/config.h>
#include <refrakt/effect.h>
#include <refrakt/provider.h>
#include <refrakt/stats.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>

#include <sys/stat.h>
#include <unistd.h>

using namespace refrakt;

static void parseContractExample()
{
    const char* text = R"([
  { "name": "sharpen", "stage": "FinalLook", "shader": "sharpen.comp",
    "needs": [], "before": [], "after": ["taa"], "resolutionScale": 1.0,
    "workgroup": [8, 8], "params": [{"name":"strength","type":"Float","def":0.5,"min":0,"max":2,"label":"Strength"}] },
  { "name": "ssao", "stage": "scene", "shader": "ssao.comp", "needs": ["depth"], "resolutionScale": 0.5,
    "workgroup": [16, 4], "params": [{"name":"on","type":"Bool","def":true}, {"name":"n","type":"Int","def":3,"min":1,"max":8}] },
  { "name": "bad", "stage": "Nope", "shader": "x.comp" },
  { "stage": "Scene", "shader": "x.comp" },
  { "name": "sharpen", "stage": "Scene", "shader": "dup.comp" }
])";
    std::vector<std::string> errs;
    auto d = parseEffectsJson(text, &errs);
    CHECK_EQ(d.size(), 2u);
    CHECK_EQ(errs.size(), 3u);
    CHECK(anyContains(errs, "unknown stage Nope"));
    CHECK(anyContains(errs, "missing name"));
    CHECK(anyContains(errs, "duplicate sharpen"));
    if (d.size() == 2) {
        const auto& s = d[0];
        CHECK_EQ(s.info.name, "sharpen");
        CHECK(s.info.stage == Stage::FinalLook);
        CHECK_EQ(s.shader, "sharpen.comp");
        CHECK(s.info.after == std::vector<std::string>{"taa"});
        CHECK(s.workgroup[0] == 8 && s.workgroup[1] == 8);
        CHECK_EQ(s.info.params.size(), 1u);
        CHECK_EQ(s.info.params[0].name, "strength");
        CHECK(s.info.params[0].type == ParamDesc::Float);
        CHECK_EQ(s.info.params[0].def, 0.5f);
        CHECK_EQ(s.info.params[0].max, 2.f);
        CHECK_EQ(s.info.params[0].label, "Strength");
        const auto& a = d[1];
        CHECK(a.info.stage == Stage::Scene);
        CHECK(a.info.needs == std::vector<std::string>{"depth"});
        CHECK_EQ(a.info.resolutionScale, 0.5f);
        CHECK(a.workgroup[0] == 16 && a.workgroup[1] == 4);
        CHECK(a.info.params.size() == 2 && a.info.params[0].type == ParamDesc::Bool && a.info.params[0].def == 1.f);
        CHECK(a.info.params.size() == 2 && a.info.params[1].type == ParamDesc::Int && a.info.params[1].def == 3.f);
    }
    // object form + trailing commas
    auto o = parseEffectsJson(R"({"effects": [{"name":"v","stage":"final","shader":"v.comp",},]})", &errs);
    CHECK(o.size() == 1 && o[0].info.stage == Stage::FinalLook);
    // native (C++) entries: no shader needed
    errs.clear();
    auto n = parseEffectsJson(R"([{"name":"taa","stage":"Temporal","native":true,"needs":["history"]}])", &errs);
    CHECK(n.size() == 1 && n[0].native && errs.empty());
    errs.clear();
    CHECK(parseEffectsJson("{not json", &errs).empty());
    CHECK_EQ(errs.size(), 1u);
}

static void jsonBasics()
{
    auto v = json::parse(R"({"a": [1, -2.5e1, true, null, "x\"é\n"], "b": {}})");
    CHECK(v.has_value());
    if (v) {
        const auto* a = v->get("a");
        CHECK(a && a->isArr() && a->a.size() == 5);
        CHECK(a && a->a[1].n == -25.0);
        CHECK(a && a->a[4].s == "x\"\xc3\xa9\n");
    }
    CHECK(!json::parse("[1,2"));
    CHECK(!json::parse("1 2"));
    CHECK_EQ(json::quote("a\"b\n"), "\"a\\\"b\\n\"");
}

static void spirvLookupAndRegister()
{
    char tmpl[] = "/tmp/refrakt-test-fx-XXXXXX";
    char* dir = mkdtemp(tmpl);
    CHECK(dir != nullptr);
    if (!dir) return;
    std::string d = dir;
    {
        std::ofstream f(d + "/effects.json");
        f << R"([{"name":"tint","stage":"FinalLook","shader":"tint.comp"},
                 {"name":"missing","stage":"FinalLook","shader":"missing.comp"}])";
    }
    {
        std::ofstream f(d + "/tint.comp.spv", std::ios::binary);
        uint32_t words[5] = {0x07230203u, 0x00010300u, 0, 1, 0};
        f.write(reinterpret_cast<const char*>(words), sizeof words);
    }
    auto p = findSpirv(d, "tint.comp");
    CHECK(p && *p == d + "/tint.comp.spv");
    CHECK(!findSpirv(d, "missing.comp"));
    auto w = readSpirvFile(d + "/tint.comp.spv");
    CHECK(w && w->size() == 5);
    CHECK_EQ(registerGenericEffects(d), 1);
    CHECK(hasEffect("tint"));
    CHECK(!hasEffect("missing"));
    auto e = createEffect("tint");
    CHECK(e && e->info().name == "tint");

    // stats.json writer
    Stats s;
    s.enabled = true;
    s.chain = {"tint"};
    s.warnings = {"a \"quoted\" warning"};
    s.gpuPasses = {{"tint", 0.25}};
    s.depthSource = "engine";
    s.motionSource = "engine";
    StatsWriter sw(d + "/stats.json");
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 61; ++i) sw.notePresent(t0 + std::chrono::microseconds(16667 * i));
    CHECK(sw.maybeWrite(s, t0 + std::chrono::seconds(2)));
    CHECK(!sw.maybeWrite(s, t0 + std::chrono::milliseconds(2500)));
    CHECK(s.fps > 59.0 && s.fps < 61.0);
    CHECK(s.presentP50Ms > 16.0 && s.presentP50Ms < 17.0);
    std::ifstream in(d + "/stats.json");
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto parsed = json::parse(text);
    CHECK(parsed && parsed->get("chain") && parsed->get("gpu_ms"));
    CHECK(text.find("\"depth_source\": \"engine\"") != std::string::npos);
    CHECK(text.find("\"motion_source\": \"engine\"") != std::string::npos);

    std::remove((d + "/stats.json").c_str());
    std::remove((d + "/effects.json").c_str());
    std::remove((d + "/tint.comp.spv").c_str());
    rmdir(d.c_str());
}

// Injector mode: engine-backed providers, source names, and the skip reason.
// "AI depth off" must never be the reason while the game's own depth is the provider.
static void engineSources()
{
    CHECK(!engineBacked("depth"));
    setEngineBacked("depth", true);
    CHECK(engineBacked("depth") && !engineBacked("motion"));
    setEngineBacked("depth", false);
    CHECK(!engineBacked("depth"));

    CHECK(std::string(depthSourceName(kDepthEngine)) == "engine");
    CHECK(std::string(depthSourceName(kDepthModelCalibrated)) == "model-calibrated");
    CHECK(std::string(depthSourceName(kDepthNone)) == "none");
    CHECK(std::string(motionSourceName(kMotionEngine, true)) == "engine");
    CHECK(std::string(motionSourceName(kMotionUnknown, true)) == "unknown");
    CHECK(std::string(motionSourceName(kMotionUnknown, false)) == "none");
    CHECK(depthSourceOf(nullptr) == kDepthNone);

    const std::string inj = noDepthReason(true, false, false);
    CHECK(inj.find("AI depth off") == std::string::npos && inj.find("engine depth") != std::string::npos);
    CHECK(noDepthReason(true, true, false).find("AI depth off") == std::string::npos);
    CHECK(noDepthReason(false, false, false).find("AI depth off") != std::string::npos);  // post mode: the switch
    CHECK(noDepthReason(false, true, true).find("unavailable") != std::string::npos);
}

// "optionalNeeds": provider requested while a parameter is on (dof respect_hud).
static void optionalNeeds()
{
    std::vector<std::string> errs;
    auto d = parseEffectsJson(R"([{"name":"dof","stage":"Scene","shader":"dof.comp","needs":["depth"],
        "optionalNeeds":{"hud_mask":"respect_hud","motion":""},
        "params":[{"name":"respect_hud","type":"Bool","def":1,"min":0,"max":1}]},
        {"name":"bad","stage":"Scene","shader":"b.comp","optionalNeeds":["hud_mask"]}])", &errs);
    CHECK_EQ(d.size(), 1u);
    CHECK(anyContains(errs, "optionalNeeds must be an object"));
    if (d.empty()) return;
    const EffectInfo& inf = d[0].info;
    CHECK_EQ(inf.optionalNeeds.size(), 2u);
    Config cfg;
    CHECK((activeOptionalNeeds(cfg, inf) == std::set<std::string>{"hud_mask", "motion"}));  // default on
    cfg.effectParams["dof"]["respect_hud"] = 0.f;
    CHECK((activeOptionalNeeds(cfg, inf) == std::set<std::string>{"motion"}));            // gate off
    cfg.effectParams["dof"]["respect_hud"] = 1.f;
    CHECK((activeOptionalNeeds(cfg, inf) == std::set<std::string>{"hud_mask", "motion"}));
}

int main()
{
    parseContractExample();
    optionalNeeds();
    engineSources();
    jsonBasics();
    spirvLookupAndRegister();
    return finish("effects_json");
}
