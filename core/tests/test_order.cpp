// SPDX-License-Identifier: MIT-0
#include "check.h"

#include <refrakt/chain.h>

#include <algorithm>
#include <map>

using namespace refrakt;

namespace {

EffectInfo fx(std::string name, Stage st, std::vector<std::string> after = {}, std::vector<std::string> before = {},
              std::vector<std::string> needs = {})
{
    EffectInfo e;
    e.name = std::move(name);
    e.stage = st;
    e.after = std::move(after);
    e.before = std::move(before);
    e.needs = std::move(needs);
    return e;
}

// Runs autoOrder with rank = position in `registry`, returns names in order.
struct Run {
    std::vector<std::string> names;
    OrderResult r;
};

Run run(const std::vector<EffectInfo>& chain, const std::vector<std::string>& registry,
        const std::set<std::string>& providers = {})
{
    std::vector<const EffectInfo*> infos;
    std::vector<size_t> rank;
    for (const auto& e : chain) {
        infos.push_back(&e);
        auto it = std::find(registry.begin(), registry.end(), e.name);
        rank.push_back(it == registry.end() ? 1000 : static_cast<size_t>(it - registry.begin()));
    }
    Run out;
    out.r = autoOrder(infos, rank, [&](std::string_view n) {
        return n == "history" || providers.count(std::string(n)) > 0;
    });
    for (size_t i : out.r.order) out.names.push_back(chain[i].name);
    return out;
}

using V = std::vector<std::string>;

void stages()
{
    std::vector<EffectInfo> c = {
        fx("vignette", Stage::FinalLook), fx("taa", Stage::Temporal), fx("ao", Stage::Scene),
        fx("dlss5", Stage::Neural), fx("scene_cut", Stage::Analysis),
    };
    V reg = {"vignette", "taa", "ao", "dlss5", "scene_cut"};
    auto r = run(c, reg);
    CHECK(r.names == (V{"scene_cut", "ao", "dlss5", "taa", "vignette"}));
    CHECK(r.r.warnings.empty());
}

void registryTies()
{
    std::vector<EffectInfo> c = {fx("c", Stage::FinalLook), fx("a", Stage::FinalLook), fx("b", Stage::FinalLook)};
    auto r = run(c, {"b", "c", "a"});
    CHECK(r.names == (V{"b", "c", "a"}));
}

void beforeAfter()
{
    // registry order would be grain, sharpen, vignette, grade
    std::vector<EffectInfo> c = {
        fx("grain", Stage::FinalLook, {"vignette"}),          // grain after vignette
        fx("sharpen", Stage::FinalLook, {}, {"grade"}),       // sharpen before grade (already)
        fx("vignette", Stage::FinalLook, {"grade"}),          // vignette after grade
        fx("grade", Stage::FinalLook),
    };
    auto r = run(c, {"grain", "sharpen", "vignette", "grade"});
    CHECK(r.names == (V{"sharpen", "grade", "vignette", "grain"}));
    CHECK(r.r.warnings.empty());

    // hints to effects not in the chain are ignored silently
    std::vector<EffectInfo> c2 = {fx("sharpen", Stage::FinalLook, {"taa"}), fx("vignette", Stage::FinalLook)};
    auto r2 = run(c2, {"vignette", "sharpen"});
    CHECK(r2.names == (V{"vignette", "sharpen"}));
    CHECK(r2.r.warnings.empty());
}

void crossStage()
{
    // consistent cross-stage edge: silently satisfied
    std::vector<EffectInfo> c = {fx("sharpen", Stage::FinalLook, {"taa"}), fx("taa", Stage::Temporal)};
    auto r = run(c, {"sharpen", "taa"});
    CHECK(r.names == (V{"taa", "sharpen"}));
    CHECK(r.r.warnings.empty());
    // contradicting: stage wins, warning
    std::vector<EffectInfo> c2 = {fx("sharpen", Stage::FinalLook, {}, {"taa"}), fx("taa", Stage::Temporal)};
    auto r2 = run(c2, {"sharpen", "taa"});
    CHECK(r2.names == (V{"taa", "sharpen"}));
    CHECK(anyContains(r2.r.warnings, "ignored constraint sharpen before taa"));
}

void cycles()
{
    std::vector<EffectInfo> c = {
        fx("a", Stage::FinalLook, {"b"}), fx("b", Stage::FinalLook, {"a"}), fx("x", Stage::Scene),
        fx("y", Stage::Scene, {}, {"x"}),
    };
    auto r = run(c, {"x", "y", "b", "a"});
    // Scene stage unaffected (y before x), FinalLook falls back to registry order (b, a).
    CHECK(r.names == (V{"y", "x", "b", "a"}));
    CHECK(anyContains(r.r.warnings, "ordering cycle in stage FinalLook"));
    CHECK(!anyContains(r.r.warnings, "stage Scene"));
}

void splitViewLast()
{
    std::vector<EffectInfo> c = {
        fx("split_view", Stage::Analysis, {}, {"sharpen"}), fx("sharpen", Stage::FinalLook),
        fx("taa", Stage::Temporal, {"split_view"}),
    };
    auto r = run(c, {"split_view", "sharpen", "taa"});
    CHECK(r.names == (V{"taa", "sharpen", "split_view"}));
    CHECK(r.r.warnings.empty());
}

void needs()
{
    std::vector<EffectInfo> c = {
        fx("ssao", Stage::Scene, {}, {}, {"depth"}), fx("taa", Stage::Temporal, {}, {}, {"motion", "history"}),
    };
    auto r = run(c, {"ssao", "taa"}, {"motion"});
    CHECK(r.names == (V{"ssao", "taa"}));  // kept
    CHECK(r.r.flagged[0]);
    CHECK(!r.r.flagged[1]);
    CHECK(anyContains(r.r.warnings, "ssao needs unavailable provider(s): depth"));
}

void duplicates()
{
    std::vector<EffectInfo> c = {fx("a", Stage::FinalLook), fx("a", Stage::FinalLook)};
    auto r = run(c, {"a"});
    CHECK(r.names == V{"a"});
    CHECK(anyContains(r.r.warnings, "duplicate effect a"));
}

void permutationInvariance()
{
    std::vector<EffectInfo> base = {
        fx("grain", Stage::FinalLook, {"vignette"}), fx("vignette", Stage::FinalLook),
        fx("sharpen", Stage::FinalLook, {"taa"}, {"vignette"}), fx("taa", Stage::Temporal, {}, {}, {"motion"}),
        fx("ao", Stage::Scene), fx("fog", Stage::Scene, {"ao"}), fx("split_view", Stage::FinalLook),
        fx("scene_cut", Stage::Analysis),
    };
    V reg = {"split_view", "vignette", "grain", "sharpen", "fog", "ao", "taa", "scene_cut"};
    auto ref = run(base, reg, {"motion"}).names;
    CHECK(ref == (V{"scene_cut", "ao", "fog", "taa", "sharpen", "vignette", "grain", "split_view"}));
    std::vector<size_t> idx(base.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    int perms = 0;
    do {
        std::vector<EffectInfo> p;
        for (size_t i : idx) p.push_back(base[i]);
        if (run(p, reg, {"motion"}).names != ref) {
            CHECK(!"auto order depends on input order");
            break;
        }
    } while (std::next_permutation(idx.begin(), idx.end()) && ++perms < 5000);
}

void validate()
{
    auto sharpen = fx("sharpen", Stage::FinalLook, {"taa"});
    auto dlss5 = fx("dlss5", Stage::Neural);
    auto taa = fx("taa", Stage::Temporal, {}, {}, {"motion"});
    auto split = fx("split_view", Stage::FinalLook);
    auto avail = [](std::string_view n) { return n == "history"; };

    auto w = validateOrder({&sharpen, &dlss5}, avail);
    CHECK(anyContains(w, "sharpen before dlss5 (Neural)"));

    w = validateOrder({&sharpen, &taa}, avail);
    CHECK(anyContains(w, "sharpen before taa (Temporal)"));
    CHECK(anyContains(w, "sharpen should run after taa"));
    CHECK(anyContains(w, "taa needs unavailable provider(s): motion"));

    w = validateOrder({&split, &sharpen}, avail);
    CHECK(anyContains(w, "split_view should be last"));

    w = validateOrder({&dlss5, &sharpen, &split}, avail);
    CHECK(w.empty());
}

}  // namespace

int main()
{
    stages();
    registryTies();
    beforeAfter();
    crossStage();
    cycles();
    splitViewLast();
    needs();
    duplicates();
    permutationInvariance();
    validate();
    return finish("order");
}
