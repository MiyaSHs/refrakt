// SPDX-License-Identifier: MIT-0
// Every shipped preset parses, names only effects from effects.json and only
// parameters those effects declare (plus resolution_scale).
// Usage: test_presets <effects.json> <preset.ini>...
#include <refrakt/config.h>
#include <refrakt/effect.h>

#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>

using namespace refrakt;

static std::string slurp(const char* p)
{
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int main(int argc, char** argv)
{
    if (argc < 3) return 2;
    std::vector<std::string> errs;
    auto descs = parseEffectsJson(slurp(argv[1]), &errs);
    int fail = 0;
    for (auto& e : errs) {
        std::fprintf(stderr, "effects.json: %s\n", e.c_str());
        ++fail;
    }
    std::map<std::string, const EffectInfo*> fx;
    for (auto& d : descs) fx[d.info.name] = &d.info;
    for (int i = 2; i < argc; ++i) {
        std::vector<std::string> w;
        Config c = parseConfig(slurp(argv[i]), &w);
        for (auto& x : w) {
            std::fprintf(stderr, "%s: %s\n", argv[i], x.c_str());
            ++fail;
        }
        if (c.chain.empty()) {
            std::fprintf(stderr, "%s: empty chain\n", argv[i]);
            ++fail;
        }
        for (auto& n : c.chain)
            if (!fx.count(n) && n.rfind("fx:", 0) != 0) {  // fx:* = fetched ReShade effects
                std::fprintf(stderr, "%s: unknown effect %s\n", argv[i], n.c_str());
                ++fail;
            }
        for (auto& [name, params] : c.effectParams) {
            if (name.rfind("fx:", 0) == 0) continue;  // ReShade params, checked at load
            auto it = fx.find(name);
            if (it == fx.end()) {
                std::fprintf(stderr, "%s: section for unknown effect %s\n", argv[i], name.c_str());
                ++fail;
                continue;
            }
            for (auto& [k, v] : params) {
                bool ok = k == "resolution_scale";
                for (auto& p : it->second->params)
                    if (p.name == k) ok = ok || (v >= p.min && v <= p.max);
                if (!ok) {
                    std::fprintf(stderr, "%s: %s.%s unknown or out of range\n", argv[i], name.c_str(), k.c_str());
                    ++fail;
                }
            }
        }
    }
    if (fail) return 1;
    std::printf("test_presets: ok\n");
    return 0;
}
