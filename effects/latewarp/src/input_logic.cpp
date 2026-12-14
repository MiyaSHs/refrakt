// SPDX-License-Identifier: MIT-0
#include "input_logic.h"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace refrakt::input {

namespace {
std::string lower(std::string s)
{
    for (auto& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
std::string trim(const std::string& s)
{
    size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}
}  // namespace

MouseFilter MouseFilter::parse(const std::string& spec)
{
    MouseFilter f;
    const std::string s = lower(trim(spec));
    if (s.empty() || s == "auto") return f;
    if (s == "all") {
        f.mode = All;
        return f;
    }
    f.mode = Names;
    size_t p = 0;
    while (p <= s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        std::string n = trim(s.substr(p, q - p));
        if (!n.empty()) f.names.push_back(n);
        p = q + 1;
    }
    if (f.names.empty()) f.mode = Auto;
    return f;
}

bool MouseFilter::admits(const std::string& deviceName) const
{
    if (mode != Names) return true;
    const std::string n = lower(deviceName);
    for (auto& s : names)
        if (n.find(s) != std::string::npos) return true;
    return false;
}

ActivityPicker::Entry& ActivityPicker::entry(int dev, int64_t tNs)
{
    for (auto& e : e_)
        if (e.dev == dev) {
            const double dt = double(tNs - e.t) * 1e-9;
            if (dt > 0) e.score *= std::exp(-dt);  // tau = 1 s
            e.t = std::max(e.t, tNs);
            return e;
        }
    e_.push_back({dev, 0.0, tNs});
    return e_.back();
}

bool ActivityPicker::report(int dev, int64_t tNs)
{
    Entry& me = entry(dev, tNs);
    me.score += 1.0;
    if (sel_ < 0) sel_ = dev;
    if (dev == sel_) {
        selLast_ = tNs;
        return true;
    }
    double selScore = 0;
    for (auto& e : e_)
        if (e.dev == sel_) {
            const double dt = double(tNs - e.t) * 1e-9;
            selScore = e.score * (dt > 0 ? std::exp(-dt) : 1.0);
        }
    const bool selIdle = tNs - selLast_ > 250'000'000;
    if ((selIdle && me.score >= 3.0) || (me.score > 20.0 && me.score > 4.0 * selScore)) {
        sel_ = dev;
        selLast_ = tNs;
        return true;
    }
    return false;
}

void ActivityPicker::forget(int dev)
{
    std::erase_if(e_, [&](const Entry& e) { return e.dev == dev; });
    if (sel_ == dev) sel_ = -1;
}

int linuxKeyToVk(int c)
{
    // Linux input-event-codes.h layout (stable ABI).
    static const struct {
        int lin, vk;
    } kMap[] = {
        {1, 0x1B},   {12, 0xBD},  {13, 0xBB},  {14, 0x08},  {15, 0x09},  {26, 0xDB},  {27, 0xDD},
        {28, 0x0D},  {29, 0xA2},  {39, 0xBA},  {40, 0xDE},  {41, 0xC0},  {42, 0xA0},  {43, 0xDC},
        {51, 0xBC},  {52, 0xBE},  {53, 0xBF},  {54, 0xA1},  {55, 0x6A},  {56, 0xA4},  {57, 0x20},
        {58, 0x14},  {69, 0x90},  {70, 0x91},  {71, 0x67},  {72, 0x68},  {73, 0x69},  {74, 0x6D},
        {75, 0x64},  {76, 0x65},  {77, 0x66},  {78, 0x6B},  {79, 0x61},  {80, 0x62},  {81, 0x63},
        {82, 0x60},  {83, 0x6E},  {87, 0x7A},  {88, 0x7B},  {96, 0x0D},  {97, 0xA3},  {98, 0x6F},
        {99, 0x2C},  {100, 0xA5}, {102, 0x24}, {103, 0x26}, {104, 0x21}, {105, 0x25}, {106, 0x27},
        {107, 0x23}, {108, 0x28}, {109, 0x22}, {110, 0x2D}, {111, 0x2E}, {119, 0x13}, {125, 0x5B},
        {126, 0x5C}, {127, 0x5D},
    };
    if (c >= 2 && c <= 10) return 0x31 + (c - 2);  // 1..9
    if (c == 11) return 0x30;                      // 0
    static const char kRows[] = "QWERTYUIOP";      // 16..25
    if (c >= 16 && c <= 25) return kRows[c - 16];
    static const char kRow2[] = "ASDFGHJKL";  // 30..38
    if (c >= 30 && c <= 38) return kRow2[c - 30];
    static const char kRow3[] = "ZXCVBNM";  // 44..50
    if (c >= 44 && c <= 50) return kRow3[c - 44];
    if (c >= 59 && c <= 68) return 0x70 + (c - 59);  // F1..F10
    for (auto& m : kMap)
        if (m.lin == c) return m.vk;
    return 0;
}

int linuxButtonToFx(int code)
{
    switch (code) {
    case 0x110: return 0;  // BTN_LEFT
    case 0x111: return 1;  // BTN_RIGHT
    case 0x112: return 2;  // BTN_MIDDLE
    case 0x113: return 3;  // BTN_SIDE
    case 0x114: return 4;  // BTN_EXTRA
    default: return -1;
    }
}

void CursorEstimate::update(int64_t cumX, int64_t cumY, uint32_t w, uint32_t h)
{
    if (!init || x < 0) {
        x = float(w) * 0.5f;
        y = float(h) * 0.5f;
        init = true;
    } else {
        x += float(cumX - lastX);
        y += float(cumY - lastY);
    }
    lastX = cumX;
    lastY = cumY;
    x = std::clamp(x, 0.f, w ? float(w - 1) : 0.f);
    y = std::clamp(y, 0.f, h ? float(h - 1) : 0.f);
}

}  // namespace refrakt::input
