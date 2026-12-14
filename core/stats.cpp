// SPDX-License-Identifier: MIT-0
#include <refrakt/cnum.h>
#include "json.h"

#include <refrakt/log.h>
#include <refrakt/stats.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>

#include <unistd.h>

namespace refrakt {
namespace {

std::string num(double v)
{
    if (!std::isfinite(v)) return "0";
    return formatFixed(v, 3);  // never a ',' decimal separator (process locale)
}

std::string strArray(const std::vector<std::string>& v)
{
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + json::quote(v[i]);
    return s + "]";
}

double percentile(std::vector<double> v, double p)
{
    if (v.empty()) return 0;
    size_t k = static_cast<size_t>(std::clamp(p, 0.0, 1.0) * (v.size() - 1) + 0.5);
    std::nth_element(v.begin(), v.begin() + static_cast<long>(k), v.end());
    return v[k];
}

constexpr size_t kWindow = 600;  // ~10 s at 60 Hz

}  // namespace

std::string statsToJson(const Stats& s)
{
    std::string o = "{\n";
    o += "  \"version\": 1,\n";
    o += "  \"mode\": " + json::quote(s.mode) + ",\n";
    if (!s.depthSource.empty()) o += "  \"depth_source\": " + json::quote(s.depthSource) + ",\n";
    if (!s.motionSource.empty()) o += "  \"motion_source\": " + json::quote(s.motionSource) + ",\n";
    if (!s.jitterSource.empty()) o += "  \"jitter_source\": " + json::quote(s.jitterSource) + ",\n";
    if (!s.profile.empty()) o += "  \"profile\": " + json::quote(s.profile) + ",\n";
    if (isBackgroundProcess()) o += "  \"background\": true,\n";
    o += std::string("  \"enabled\": ") + (s.enabled ? "true" : "false") + ",\n";
    o += "  \"width\": " + std::to_string(s.width) + ",\n";
    o += "  \"height\": " + std::to_string(s.height) + ",\n";
    o += "  \"presents\": " + std::to_string(s.presents) + ",\n";
    o += "  \"processed\": " + std::to_string(s.processed) + ",\n";
    o += "  \"fps\": " + num(s.fps) + ",\n";
    o += "  \"present_interval_ms\": {\"p50\": " + num(s.presentP50Ms) + ", \"p99\": " + num(s.presentP99Ms) + "},\n";
    o += "  \"gpu_ms\": {\"total\": " + num(s.gpuTotalMs) + ", \"passes\": {";
    for (size_t i = 0; i < s.gpuPasses.size(); ++i)
        o += (i ? ", " : "") + json::quote(s.gpuPasses[i].first) + ": " + num(s.gpuPasses[i].second);
    o += "}},\n";
    if (!s.governorJson.empty()) o += "  \"governor\": " + s.governorJson + ",\n";
    if (!s.fpsTargetJson.empty()) o += "  \"fps_target\": " + s.fpsTargetJson + ",\n";
    o += "  \"chain\": " + strArray(s.chain) + ",\n";
    o += "  \"warnings\": " + strArray(s.warnings) + "\n";
    o += "}\n";
    return o;
}

StatsWriter::StatsWriter(std::string path) : path_(std::move(path))
{
    if (path_.empty()) path_ = statsDir() + "/stats.json";
}

void StatsWriter::notePresent(std::chrono::steady_clock::time_point t)
{
    if (haveLast_) {
        intervalsMs_.push_back(std::chrono::duration<double, std::milli>(t - last_).count());
        if (intervalsMs_.size() > kWindow) intervalsMs_.pop_front();
    }
    last_ = t;
    haveLast_ = true;
}

void StatsWriter::fillTiming(Stats& s) const
{
    std::vector<double> v(intervalsMs_.begin(), intervalsMs_.end());
    // fps over the last second of intervals
    double sum = 0;
    size_t n = 0;
    for (auto it = intervalsMs_.rbegin(); it != intervalsMs_.rend() && sum < 1000.0; ++it, ++n) sum += *it;
    s.fps = sum > 0 ? n * 1000.0 / sum : 0;
    s.presentP50Ms = percentile(v, 0.50);
    s.presentP99Ms = percentile(v, 0.99);
}

bool StatsWriter::maybeWrite(Stats& s, std::chrono::steady_clock::time_point now)
{
    if (lastWrite_.time_since_epoch().count() && now - lastWrite_ < std::chrono::seconds(1)) return false;
    lastWrite_ = now;
    return writeNow(s);
}

bool StatsWriter::writeNow(Stats& s)
{
    fillTiming(s);
    const std::string tmp = path_ + ".tmp." + std::to_string(::getpid());
    {
        std::ofstream f(tmp, std::ios::trunc);
        if (!f) return false;
        f << statsToJson(s);
        if (!f) return false;
    }
    if (std::rename(tmp.c_str(), path_.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

}  // namespace refrakt
