// SPDX-License-Identifier: MIT-0
// Frame-rate target controller (adapted from Photon DYN): engage / check /
// hold / release / probation, against a simulated frame time.
#include "check.h"

#include <refrakt/fps_target.h>

#include <cmath>
#include <functional>

using namespace refrakt;

namespace {

// Simulated game: the frame time is base + the sum of the effects' costs that are
// not saved by an engaged step. savingMs[i] = what step i really saves.
struct Sim {
    FpsController c;
    double t = 0;
    double base = 10;  // ms without the steps' savings
    std::vector<double> saving;
    std::function<double(double)> extra = [](double) { return 0.0; };
    int changes = 0;
    double frameMs() const
    {
        double ms = base;
        for (size_t i = 0; i < c.steps().size(); ++i)
            if (c.engaged(i)) ms -= saving[i];
        return ms;
    }
    void run(double seconds)
    {
        const double end = t + seconds;
        while (t < end) {
            const double ms = frameMs() + extra(t);
            t += ms / 1000.0;
            if (c.onFrame(t, ms)) ++changes;
        }
    }
};

std::vector<QualityStep> steps3()
{
    std::vector<QualityStep> s;
    for (auto& q : qualityStepsFor("refrakt_gtao", 0.5f)) s.push_back(q);  // quality 1, 0, scale .75, .5
    for (auto& q : depthRateSteps()) s.push_back(q);
    return s;
}

void stepLists()
{
    auto g = qualityStepsFor("refrakt_gtao", 0.5f);
    CHECK_EQ(g.size(), size_t(4));
    CHECK(g[0].kind == StepKind::Param && g[0].param == "quality" && g[0].value == 1.f);
    CHECK(g[1].kind == StepKind::Param && g[1].value == 0.f);
    CHECK(g[2].kind == StepKind::Scale && g[2].value == 0.75f);
    CHECK(g[3].kind == StepKind::Scale && g[3].value == 0.5f);
    // minScale 0.75: one scale step only; not scalable, no knob: nothing
    auto s = qualityStepsFor("fog_depth", 0.75f);
    CHECK_EQ(s.size(), size_t(1));
    CHECK(qualityStepsFor("sharpen", 1.f).empty());
    // auto quality counts as high
    const QualityKnob* k = qualityKnob("refrakt_ssr");
    CHECK(k != nullptr);
    CHECK_EQ(knobLevel(*k, 4.f), 2.f);
    CHECK_EQ(knobLevel(*k, 3.f), 3.f);
    CHECK(qualityKnob("sharpen") == nullptr);
    auto d = depthRateSteps();
    CHECK(d.size() == 2 && d[0].value == 30.f && d[1].value == 20.f && d[0].kind == StepKind::DepthRate);
    // config
    CHECK_EQ(fpsTargetFromConfig(parseConfig("[general]\nfps_target = 60\n")), 60.0);
    CHECK_EQ(fpsTargetFromConfig(parseConfig("[general]\nfps_target = off\n")), 0.0);
    CHECK_EQ(fpsTargetFromConfig(parseConfig("[general]\nfps_target = 0\n")), 0.0);
    CHECK_EQ(fpsTargetFromConfig(parseConfig("")), 0.0);
    CHECK_EQ(fpsTargetFromConfig(parseConfig("[general]\nfps_target = 5\n")), 10.0);
    // depth rate cap channel
    setFpsTargetDepthRateCap(30.f);
    CHECK_EQ(fpsTargetDepthRateCap(), 30.f);
    setFpsTargetDepthRateCap(0.f);
    CHECK_EQ(fpsTargetDepthRateCap(), 0.f);
}

// Over budget: the costliest step is engaged first, the frame rate recovers,
// nothing ping-pongs while the load stays.
void engagesCostliest()
{
    Sim s;
    s.c.setSteps(steps3());
    s.saving = {0.5, 0.4, 3.0, 1.5, 0.0, 0.0};
    s.c.setExpected("refrakt_gtao:quality:1", 0.6);
    s.c.setExpected("refrakt_gtao:quality:0", 0.5);
    s.c.setExpected("refrakt_gtao:scale:0.75", 3.2);
    s.c.setExpected("refrakt_gtao:scale:0.50", 1.8);
    s.c.configure(60);  // budget 16.67 ms
    s.base = 17.5;      // ~57 fps
    s.run(4.0);
    CHECK(s.c.engaged("refrakt_gtao:scale:0.75"));
    CHECK(!s.c.engaged("refrakt_gtao:quality:1"));
    CHECK(!s.c.engaged("depth:rate:30"));
    CHECK(s.frameMs() < 16.67);
    const int ch = s.changes;
    s.run(20.0);  // 14.5 ms = 87 % of the budget: neither engage (90 %) nor release (75 %)
    CHECK_EQ(s.changes, ch);
    CHECK(s.c.engaged("refrakt_gtao:scale:0.75"));
    CHECK(s.c.statusJson().find("refrakt_gtao:scale:0.75") != std::string::npos);
}

// Steps that do not help (CPU-bound game): undone, and the controller holds.
void didNotHelpHolds()
{
    Sim s;
    s.c.setSteps(steps3());
    s.saving = {0, 0, 0, 0, 0, 0};
    s.c.setExpected("refrakt_gtao:scale:0.75", 2.0);
    s.c.configure(60);
    s.base = 20;
    s.run(6.0);
    CHECK_EQ(s.c.engagedCount(), size_t(0));  // engaged, measured, undone
    CHECK(s.changes >= 2);
    CHECK(s.c.lastAction().find("did not help") != std::string::npos);
    const int ch = s.changes;
    s.run(4.0);  // held 10 s: nothing moves
    CHECK_EQ(s.changes, ch);
    s.run(10.0);  // hold over: tries again, undone again (hold doubles)
    CHECK(s.changes > ch);
    CHECK_EQ(s.c.engagedCount(), size_t(0));
}

// Load goes away: LIFO release after 4 s under 75 %; a release that makes a dip
// is re-engaged and barred.
void releaseAndProbation()
{
    Sim s;
    s.c.setSteps(steps3());
    s.saving = {0.5, 0.4, 3.0, 1.5, 0.0, 0.0};
    s.c.setExpected("refrakt_gtao:scale:0.75", 3.2);
    s.c.configure(60);
    s.base = 17.5;
    s.run(4.0);
    CHECK(s.c.engaged("refrakt_gtao:scale:0.75"));
    // the scene gets lighter: 9 ms with the step, 12 ms without (72 % of the budget)
    s.base = 12;
    s.run(8.0);
    CHECK_EQ(s.c.engagedCount(), size_t(0));
    CHECK(s.c.lastAction().find("release") == 0);

    // heavy again; then light enough to release, but the release itself dips
    Sim d;
    d.c.setSteps(steps3());
    d.saving = {0.5, 0.4, 5.0, 1.5, 0.0, 0.0};
    d.c.setExpected("refrakt_gtao:scale:0.75", 5.0);
    d.c.configure(60);
    d.base = 17.5;
    d.run(4.0);
    CHECK(d.c.engaged("refrakt_gtao:scale:0.75"));
    d.base = 16.0;  // 11 ms engaged (66 %) -> released; 16 ms without (96 %) -> dip -> back on, barred
    d.run(8.0);
    CHECK(d.c.engaged("refrakt_gtao:scale:0.75"));
    CHECK(d.c.lastAction().find("barred") != std::string::npos);
    const int ch = d.changes;
    d.run(20.0);  // barred 30 s: stays engaged
    CHECK_EQ(d.changes, ch);
}

// Hitches are ignored; unmeasured steps only when nothing measured is worth it;
// unavailable steps never; switching off releases everything.
void misc()
{
    Sim s;
    s.c.setSteps(steps3());
    s.saving = {0, 0, 0, 0, 3.0, 1.0};
    for (const char* n : {"refrakt_gtao:quality:1", "refrakt_gtao:quality:0", "refrakt_gtao:scale:0.75",
                          "refrakt_gtao:scale:0.50"})
        s.c.setAvailable(n, false);  // e.g. AO already at low quality / half res
    s.c.configure(60);
    s.base = 17.5;
    s.extra = [](double t) { return std::fmod(t, 1.0) < 0.004 ? 400.0 : 0.0; };  // one 400 ms hitch a second
    s.run(5.0);
    CHECK(s.c.engaged("depth:rate:30"));  // the only available one, unmeasured
    for (const char* n : {"refrakt_gtao:quality:1", "refrakt_gtao:scale:0.75"}) CHECK(!s.c.engaged(n));
    // rebuild keeps the engaged state of steps that stay
    auto st = steps3();
    st.erase(st.begin());
    s.c.setSteps(st);
    CHECK(s.c.engaged("depth:rate:30"));
    CHECK_EQ(s.c.engagedCount(), size_t(1));
    s.c.configure(0);
    CHECK_EQ(s.c.engagedCount(), size_t(0));
    CHECK(!s.c.engaged("depth:rate:30"));
    CHECK(!s.c.enabled());
    // off: onFrame never changes anything
    CHECK(!s.c.onFrame(100.0, 50.0));
}

// A game far below the target (20 fps for 144) still engages steps: frames of
// 7 budgets are not hitches when they are the norm.
void farBelowTarget()
{
    Sim s;
    s.c.setSteps(steps3());
    s.saving = {0, 0, 10.0, 5.0, 0.0, 0.0};
    s.c.setExpected("refrakt_gtao:scale:0.75", 10.0);
    s.c.setExpected("refrakt_gtao:scale:0.50", 5.0);
    s.c.configure(144);
    s.base = 50;
    s.run(6.0);
    CHECK(s.c.engaged("refrakt_gtao:scale:0.75"));
    s.run(6.0);
    CHECK(s.c.engaged("refrakt_gtao:scale:0.50"));  // still over: the next one
}

}  // namespace

int main()
{
    stepLists();
    engagesCostliest();
    didNotHelpHolds();
    releaseAndProbation();
    misc();
    farBelowTarget();
    return finish("test_fps_target");
}
