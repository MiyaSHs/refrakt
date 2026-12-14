// SPDX-License-Identifier: MIT-0
// Auto order and order validation (pure logic, unit-tested without a GPU).
#include <refrakt/chain.h>
#include <refrakt/provider.h>

#include <algorithm>
#include <climits>
#include <map>
#include <set>
#include <tuple>

namespace refrakt {
namespace {

constexpr std::string_view kSplitView = "split_view";

bool defaultAvailable(std::string_view n) { return isBuiltinNeed(n) || hasProvider(n); }

std::vector<std::string> unmetNeeds(const EffectInfo& e, const ProviderAvailable& avail)
{
    std::vector<std::string> r;
    for (const auto& n : e.needs)
        if (!(avail ? avail(n) : defaultAvailable(n))) r.push_back(n);
    return r;
}

std::string joinNames(const std::vector<std::string>& v)
{
    std::string s;
    for (const auto& x : v) s += (s.empty() ? "" : ", ") + x;
    return s;
}

}  // namespace

OrderResult autoOrder(const std::vector<const EffectInfo*>& infos, const std::vector<size_t>& rankIn,
                      const ProviderAvailable& available)
{
    OrderResult res;
    const size_t n = infos.size();
    res.flagged.assign(n, false);

    // Sort key: (registry rank, name, input index) -> deterministic, input-order independent.
    std::vector<size_t> rank(n);
    for (size_t i = 0; i < n; ++i)
        rank[i] = i < rankIn.size() ? rankIn[i] : effectRank(infos[i]->name);
    auto less = [&](size_t a, size_t b) {
        return std::tie(rank[a], infos[a]->name, a) < std::tie(rank[b], infos[b]->name, b);
    };

    // Dedupe by name: keep the occurrence with the smallest key.
    std::vector<size_t> all(n);
    for (size_t i = 0; i < n; ++i) all[i] = i;
    std::sort(all.begin(), all.end(), less);
    std::map<std::string, size_t, std::less<>> byName;
    std::vector<size_t> nodes;
    for (size_t i : all) {
        if (!infos[i]) continue;
        if (byName.count(infos[i]->name)) {
            res.warnings.push_back("duplicate effect " + infos[i]->name + " ignored");
            continue;
        }
        byName[infos[i]->name] = i;
        nodes.push_back(i);
    }

    // Needs.
    for (size_t i : nodes) {
        auto miss = unmetNeeds(*infos[i], available);
        if (!miss.empty()) {
            res.flagged[i] = true;
            res.warnings.push_back(infos[i]->name + " needs unavailable provider(s): " + joinNames(miss));
        }
    }

    // Partition: split_view goes last regardless of stage.
    std::vector<size_t> tail;
    std::map<Stage, std::vector<size_t>> stages;
    for (size_t i : nodes) {
        if (infos[i]->name == kSplitView) tail.push_back(i);
        else stages[infos[i]->stage].push_back(i);
    }

    // Edges within a stage; cross-stage contradictions warn.
    std::map<size_t, std::set<size_t>> succ;  // a -> b means a runs before b
    auto addEdge = [&](size_t a, size_t b) {
        const auto &A = *infos[a], &B = *infos[b];
        if (A.name == kSplitView || B.name == kSplitView) return;  // split_view is last anyway
        if (A.stage == B.stage) succ[a].insert(b);
        else if (A.stage > B.stage)
            res.warnings.push_back("ignored constraint " + A.name + " before " + B.name + ": " + A.name +
                                   " is " + stageName(A.stage) + ", " + B.name + " is " + stageName(B.stage));
    };
    for (size_t i : nodes) {
        const auto& e = *infos[i];
        for (const auto& b : e.before)
            if (auto it = byName.find(b); it != byName.end() && it->second != i) addEdge(i, it->second);
        for (const auto& a : e.after)
            if (auto it = byName.find(a); it != byName.end() && it->second != i) addEdge(it->second, i);
    }

    for (auto& [stage, members] : stages) {
        std::sort(members.begin(), members.end(), less);
        std::map<size_t, int> indeg;
        for (size_t m : members) indeg[m] = 0;
        for (size_t m : members)
            for (size_t s : succ[m]) ++indeg[s];
        std::set<size_t, decltype(less)> ready(less);
        for (size_t m : members)
            if (!indeg[m]) ready.insert(m);
        std::vector<size_t> out;
        while (!ready.empty()) {
            size_t m = *ready.begin();
            ready.erase(ready.begin());
            out.push_back(m);
            for (size_t s : succ[m])
                if (--indeg[s] == 0) ready.insert(s);
        }
        if (out.size() != members.size()) {
            std::vector<std::string> cyc;
            for (size_t m : members)
                if (indeg[m] > 0) cyc.push_back(infos[m]->name);
            res.warnings.push_back(std::string("ordering cycle in stage ") + stageName(stage) + " (" +
                                   joinNames(cyc) + "); using registry order for this stage");
            out = members;  // already sorted by registry rank
        }
        res.order.insert(res.order.end(), out.begin(), out.end());
    }
    res.order.insert(res.order.end(), tail.begin(), tail.end());
    return res;
}

std::vector<std::string> validateOrder(const std::vector<const EffectInfo*>& ordered,
                                       const ProviderAvailable& available)
{
    std::vector<std::string> w;
    std::map<std::string, size_t, std::less<>> pos;
    for (size_t i = 0; i < ordered.size(); ++i) {
        if (!ordered[i]) continue;
        if (pos.count(ordered[i]->name)) w.push_back("duplicate effect " + ordered[i]->name);
        else pos[ordered[i]->name] = i;
    }
    for (size_t j = 0; j < ordered.size(); ++j) {
        if (!ordered[j]) continue;
        const auto& B = *ordered[j];
        if (B.name == kSplitView) continue;
        for (size_t i = 0; i < j; ++i) {
            if (!ordered[i] || ordered[i]->name == kSplitView) continue;
            const auto& A = *ordered[i];
            if (A.stage > B.stage)
                w.push_back(A.name + " before " + B.name + " (" + stageName(B.stage) + ")");
        }
    }
    for (size_t i = 0; i < ordered.size(); ++i) {
        if (!ordered[i]) continue;
        const auto& A = *ordered[i];
        for (const auto& b : A.before)
            if (auto it = pos.find(b); it != pos.end() && it->second < i && b != kSplitView)
                w.push_back(A.name + " should run before " + b);
        for (const auto& a : A.after)
            if (auto it = pos.find(a); it != pos.end() && it->second > i && A.name != kSplitView)
                w.push_back(A.name + " should run after " + a);
        if (A.name == kSplitView && i + 1 != ordered.size()) w.push_back("split_view should be last");
        auto miss = unmetNeeds(A, available);
        if (!miss.empty()) w.push_back(A.name + " needs unavailable provider(s): " + joinNames(miss));
    }
    return w;
}

}  // namespace refrakt
