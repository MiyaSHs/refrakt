// SPDX-License-Identifier: MIT-0
// Every shipped preset parses, names only effects from effects.json and only
// parameters those effects declare (plus resolution_scale). Shipped looks use
// refrakt's own effects only (no fx: ReShade entries: those are skipped on a
// compute-only queue, so the look would differ in post mode). Only None may
// have an empty chain. The [preset] section (optional heavy parts) is checked
// too: every optional id is in the chain, every fallback is a known effect
// with its own [effect.X] section, default.X is 0 or 1, needs.X is from
// {depth, nvidia, dlss5}, and every key belongs to an optional id.
// Usage: test_presets <effects.json> <preset.ini>...
#include <refrakt/config.h>
#include <refrakt/effect.h>

#include <cstdio>
#include <fstream>
#include <algorithm>
#include <map>
#include <set>
#include <sstream>

using namespace refrakt;

static std::string slurp(const char* p)
{
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::string trim(const std::string& s)
{
    const size_t b = s.find_first_not_of(" \t\r");
    if (b == std::string::npos) return {};
    return s.substr(b, s.find_last_not_of(" \t\r") - b + 1);
}

static std::vector<std::string> commaList(const std::string& v)
{
    std::vector<std::string> out;
    std::stringstream ss(v);
    std::string item;
    while (std::getline(ss, item, ','))
        if (!trim(item).empty()) out.push_back(trim(item));
    return out;
}

// key -> value of one section (inline " ;" comments stripped)
static std::map<std::string, std::string> iniSection(const std::string& text, const std::string& want)
{
    std::map<std::string, std::string> out;
    std::stringstream ss(text);
    std::string line, cur;
    while (std::getline(ss, line)) {
        const std::string t = trim(line);
        if (t.empty() || t[0] == ';' || t[0] == '#') continue;
        if (t[0] == '[') {
            cur = trim(t.substr(1, t.find(']') - 1));
            continue;
        }
        const size_t eq = t.find('=');
        if (cur != want || eq == std::string::npos) continue;
        std::string v = t.substr(eq + 1);
        for (size_t i = 0; i < v.size(); ++i)
            if ((v[i] == ';' || v[i] == '#') && (i == 0 || v[i - 1] == ' ' || v[i - 1] == '\t')) {
                v.resize(i);
                break;
            }
        out[trim(t.substr(0, eq))] = trim(v);
    }
    return out;
}

static int checkPresetSection(const char* file, const std::string& text, const Config& c,
                              const std::map<std::string, const EffectInfo*>& fx)
{
    const auto pre = iniSection(text, "preset");
    if (pre.empty()) return 0;
    int fail = 0;
    auto bad = [&](const std::string& msg) {
        std::fprintf(stderr, "%s: [preset] %s\n", file, msg.c_str());
        ++fail;
    };
    const auto it = pre.find("optional");
    const std::vector<std::string> opts = it == pre.end() ? std::vector<std::string>{} : commaList(it->second);
    if (opts.empty()) bad("has no optional = list");
    const std::set<std::string> ids(opts.begin(), opts.end());
    for (auto& id : opts)
        if (std::find(c.chain.begin(), c.chain.end(), id) == c.chain.end())
            bad("optional " + id + " is not in the chain");
    static const std::set<std::string> fields{"label", "needs", "default", "fallback", "cost"};
    for (auto& [k, v] : pre) {
        if (k == "optional") continue;
        const size_t dot = k.find('.');
        const std::string field = dot == std::string::npos ? k : k.substr(0, dot);
        const std::string id = dot == std::string::npos ? std::string() : k.substr(dot + 1);
        if (!fields.count(field) || !ids.count(id)) {
            bad("unknown key " + k);
            continue;
        }
        if (field == "default" && v != "0" && v != "1") bad(k + " must be 0 or 1");
        if (field == "needs")
            for (auto& n : commaList(v))
                if (n != "depth" && n != "nvidia" && n != "dlss5") bad(k + ": unknown need " + n);
        if (field == "fallback") {
            if (!fx.count(v)) bad(k + ": unknown effect " + v);
            if (!c.effectParams.count(v)) bad(k + ": no [effect." + v + "] section");
            if (ids.count(v)) bad(k + ": falls back to another optional part");
        }
        if (field == "cost" && v.find("ms") == std::string::npos) bad(k + ": expected e.g. 1080p 1.1 ms, 4K 3.2 ms");
    }
    for (auto& id : opts)
        if (!pre.count("label." + id)) bad("label." + id + " missing");
    return fail;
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
        fail += checkPresetSection(argv[i], slurp(argv[i]), c, fx);
        const std::string path = argv[i];
        const bool isNone = path.size() >= 8 && path.compare(path.size() - 8, 8, "None.ini") == 0;
        if (isNone && !c.chain.empty()) {
            std::fprintf(stderr, "%s: None must have an empty chain\n", argv[i]);
            ++fail;
        }
        if (!isNone && c.chain.empty()) {
            std::fprintf(stderr, "%s: empty chain\n", argv[i]);
            ++fail;
        }
        for (auto& n : c.chain) {
            if (n.rfind("fx:", 0) == 0) {
                std::fprintf(stderr, "%s: %s is a ReShade effect (does not run in post mode)\n", argv[i], n.c_str());
                ++fail;
            } else if (!fx.count(n)) {
                std::fprintf(stderr, "%s: unknown effect %s\n", argv[i], n.c_str());
                ++fail;
            }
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
