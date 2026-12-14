// SPDX-License-Identifier: MIT-0
#include "check.h"

#include <refrakt/effect.h>
#include <refrakt/governor.h>

using namespace refrakt;

using Passes = std::vector<std::pair<std::string, double>>;

static GovernorSettings settings()
{
    GovernorSettings s;
    s.enabled = true;
    s.budgetMs = 2.0;
    s.holdSamples = 5;
    return s;
}

static void feed(Governor& g, int n, double ssao, double sharpen, double fog)
{
    for (int i = 0; i < n; ++i) {
        Passes p;
        double total = 0.2;
        if (!g.disabled("ssao")) { p.emplace_back("ssao", ssao * g.scale("ssao") * g.scale("ssao")); total += p.back().second; }
        if (!g.disabled("sharpen")) { p.emplace_back("sharpen", sharpen); total += sharpen; }
        if (!g.disabled("fog_depth")) { p.emplace_back("fog_depth", fog); total += fog; }
        g.update(total, p);
    }
}

static void configParse()
{
    auto cfg = parseConfig("[general]\nfps_limit = 120\n[governor]\nenabled = true\nbudget_fraction = 0.5\nprotect = sharpen, taa\n");
    auto s = governorSettingsFromConfig(cfg);
    CHECK(s.enabled);
    CHECK_EQ(s.targetFps, 120.0);
    CHECK(s.effectiveBudgetMs() > 4.16 && s.effectiveBudgetMs() < 4.17);
    CHECK(s.protect.count("taa"));
    auto off = governorSettingsFromConfig(parseConfig(""));
    CHECK(!off.enabled);
    CHECK(off.effectiveBudgetMs() > 4.16 && off.effectiveBudgetMs() < 4.17);  // 25% of 60 fps
}

static void scalesThenDisablesThenRestores()
{
    Governor g;
    g.configure(settings());
    g.setEffects({{"ssao", 0.5f, 40}, {"sharpen", 1.f, 60}, {"fog_depth", 1.f, 30}});
    // In budget: nothing happens.
    feed(g, 50, 1.0, 0.3, 0.2);
    CHECK_EQ(g.actions(), 0u);
    CHECK_EQ(g.scale("ssao"), 1.0f);
    // Heavily over budget: ssao is scaled to its floor first, then fog (lowest importance) goes.
    feed(g, 400, 6.0, 0.3, 0.5);
    CHECK_EQ(g.scale("ssao"), 0.5f);
    CHECK(g.disabled("fog_depth"));
    CHECK(g.disabled("ssao") || g.smoothedMs() <= 2.0 + 1e-9 || g.disabled("sharpen"));
    // Load goes away: everything comes back, in reverse order.
    feed(g, 2000, 0.4, 0.2, 0.1);
    CHECK(!g.disabled("fog_depth"));
    CHECK(!g.disabled("ssao"));
    CHECK(!g.disabled("sharpen"));
    CHECK_EQ(g.scale("ssao"), 1.0f);
    CHECK(g.statusJson().find("\"ssao\"") != std::string::npos);
}

static void protectedAndHysteresis()
{
    auto s = settings();
    s.protect.insert("sharpen");
    Governor g;
    g.configure(s);
    g.setEffects({{"sharpen", 1.f, 10}, {"debug_depth", 1.f, 0}, {"split_view", 1.f, 0}});
    for (int i = 0; i < 200; ++i) g.update(5.0, {{"sharpen", 4.0}});
    CHECK(!g.disabled("sharpen"));
    CHECK(!g.disabled("debug_depth"));
    CHECK(!g.disabled("split_view"));

    // Hysteresis: a cost between low water and budget never toggles anything.
    Governor h;
    h.configure(settings());
    h.setEffects({{"fog_depth", 1.f, 30}});
    for (int i = 0; i < 500; ++i) h.update(1.6, {{"fog_depth", 1.4}});
    CHECK_EQ(h.actions(), 0u);
    // Disabled governor reports defaults.
    h.configure(GovernorSettings{});
    CHECK_EQ(h.scale("fog_depth"), 1.0f);
    CHECK(!h.disabled("fog_depth"));
}

static void effectsJsonFields()
{
    auto d = parseEffectsJson(R"([{"name":"debug_confidence","stage":"FinalLook","shader":"x.comp",
        "minScale":0.5,"importance":100,"upsample":"ratio","bindings":{"uMotion":"motion.2"}},
        {"name":"bad","stage":"FinalLook","shader":"y.comp","bindings":{"uNope":"x"}}])");
    CHECK_EQ(d.size(), 1u);
    if (d.size() == 1) {
        CHECK_EQ(d[0].info.minScale, 0.5f);
        CHECK_EQ(d[0].info.importance, 100);
        CHECK_EQ(d[0].upsampleMode, 1);
        CHECK_EQ(d[0].sources[1], "motion.2");
        CHECK_EQ(d[0].sources[0], "depth");
    }
}

int main()
{
    effectsJsonFields();
    configParse();
    scalesThenDisablesThenRestores();
    protectedAndHysteresis();
    return finish("test_governor");
}
