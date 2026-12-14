// SPDX-License-Identifier: MIT-0
#include "cube_lut.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace refrakt::fx {

namespace {

std::string_view trim(std::string_view s)
{
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

// Split on whitespace.
std::vector<std::string_view> tokens(std::string_view s)
{
    std::vector<std::string_view> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        size_t j = i;
        while (j < s.size() && !std::isspace(static_cast<unsigned char>(s[j]))) ++j;
        if (j > i) out.push_back(s.substr(i, j - i));
        i = j;
    }
    return out;
}

bool toFloat(std::string_view t, float& v)
{
    // std::from_chars for float is available in libstdc++ >= 11.
    auto r = std::from_chars(t.data(), t.data() + t.size(), v);
    return r.ec == std::errc() && r.ptr == t.data() + t.size();
}

bool fail(std::string* err, int line, const std::string& msg)
{
    if (err) *err = "line " + std::to_string(line) + ": " + msg;
    return false;
}

}  // namespace

std::optional<CubeLut> parseCube(std::string_view text, std::string* err)
{
    CubeLut lut;
    size_t expected = 0;
    int lineNo = 0;
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string_view::npos) nl = text.size();
        std::string_view line = text.substr(pos, nl - pos);
        pos = nl + 1;
        ++lineNo;
        if (auto h = line.find('#'); h != std::string_view::npos) line = line.substr(0, h);
        line = trim(line);
        if (line.empty()) {
            if (nl == text.size()) break;
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(line.front()))) {
            auto tk = tokens(line);
            std::string_view key = tk[0];
            if (key == "TITLE") {
                auto q1 = line.find('"');
                auto q2 = line.rfind('"');
                if (q1 != std::string_view::npos && q2 > q1)
                    lut.title = std::string(line.substr(q1 + 1, q2 - q1 - 1));
            } else if (key == "LUT_3D_SIZE") {
                float n = 0;
                if (tk.size() != 2 || !toFloat(tk[1], n) || n < 2 || n > 256 || n != std::floor(n)) {
                    fail(err, lineNo, "bad LUT_3D_SIZE");
                    return std::nullopt;
                }
                if (!lut.rgb.empty()) {
                    fail(err, lineNo, "LUT_3D_SIZE after data");
                    return std::nullopt;
                }
                lut.size = static_cast<uint32_t>(n);
                expected = size_t(lut.size) * lut.size * lut.size;
                lut.rgb.reserve(expected * 3);
            } else if (key == "LUT_1D_SIZE") {
                fail(err, lineNo, "1D LUTs are not supported");
                return std::nullopt;
            } else if (key == "DOMAIN_MIN" || key == "DOMAIN_MAX") {
                float* d = key == "DOMAIN_MIN" ? lut.domainMin : lut.domainMax;
                if (tk.size() != 4 || !toFloat(tk[1], d[0]) || !toFloat(tk[2], d[1]) ||
                    !toFloat(tk[3], d[2])) {
                    fail(err, lineNo, "bad " + std::string(key));
                    return std::nullopt;
                }
            } else if (key == "LUT_3D_INPUT_RANGE") {
                float a, b;
                if (tk.size() != 3 || !toFloat(tk[1], a) || !toFloat(tk[2], b)) {
                    fail(err, lineNo, "bad LUT_3D_INPUT_RANGE");
                    return std::nullopt;
                }
                for (int i = 0; i < 3; ++i) { lut.domainMin[i] = a; lut.domainMax[i] = b; }
            }
            // other keywords (e.g. LUT_IN_VIDEO_RANGE) are ignored
            if (nl == text.size()) break;
            continue;
        }
        auto tk = tokens(line);
        float r, g, b;
        if (tk.size() != 3 || !toFloat(tk[0], r) || !toFloat(tk[1], g) || !toFloat(tk[2], b)) {
            fail(err, lineNo, "expected 3 numbers");
            return std::nullopt;
        }
        if (lut.size == 0) {
            fail(err, lineNo, "data before LUT_3D_SIZE");
            return std::nullopt;
        }
        if (lut.rgb.size() >= expected * 3) {
            fail(err, lineNo, "too many entries");
            return std::nullopt;
        }
        lut.rgb.push_back(r);
        lut.rgb.push_back(g);
        lut.rgb.push_back(b);
        if (nl == text.size()) break;
    }
    if (lut.size == 0) {
        fail(err, lineNo, "missing LUT_3D_SIZE");
        return std::nullopt;
    }
    if (lut.rgb.size() != expected * 3) {
        fail(err, lineNo, "expected " + std::to_string(expected) + " entries, got " +
                              std::to_string(lut.rgb.size() / 3));
        return std::nullopt;
    }
    for (int i = 0; i < 3; ++i) {
        if (!(lut.domainMax[i] > lut.domainMin[i])) {
            fail(err, lineNo, "DOMAIN_MAX must be > DOMAIN_MIN");
            return std::nullopt;
        }
    }
    return lut;
}

std::optional<CubeLut> loadCubeFile(const std::string& path, std::string* err)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open " + path;
        return std::nullopt;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    std::string text = ss.str();
    return parseCube(text, err);
}

uint16_t floatToHalf(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xffu;
    uint32_t man = x & 0x7fffffu;
    if (exp == 0xffu)  // inf / nan
        return uint16_t(sign | 0x7c00u | (man ? 0x200u : 0u));
    int e = int(exp) - 127 + 15;
    if (e >= 31) return uint16_t(sign | 0x7c00u);  // overflow -> inf
    if (e <= 0) {                                    // denormal or zero
        if (e < -10) return uint16_t(sign);
        man |= 0x800000u;
        uint32_t shift = uint32_t(14 - e);
        uint32_t h = man >> shift;
        uint32_t rem = man & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (h & 1u))) ++h;
        return uint16_t(sign | h);
    }
    uint32_t h = (uint32_t(e) << 10) | (man >> 13);
    uint32_t rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;  // may carry into exponent: fine
    return uint16_t(sign | h);
}

float halfToFloat(uint16_t h)
{
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t x;
    if (exp == 0) {
        if (man == 0) {
            x = sign;
        } else {
            int e = -1;
            do { man <<= 1; ++e; } while (!(man & 0x400u));
            x = sign | (uint32_t(127 - 15 - e) << 23) | ((man & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000u | (man << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

std::vector<uint16_t> cubeToRgba16f(const CubeLut& lut)
{
    size_t n = lut.rgb.size() / 3;
    std::vector<uint16_t> out(n * 4);
    const uint16_t one = floatToHalf(1.f);
    for (size_t i = 0; i < n; ++i) {
        out[i * 4 + 0] = floatToHalf(lut.rgb[i * 3 + 0]);
        out[i * 4 + 1] = floatToHalf(lut.rgb[i * 3 + 1]);
        out[i * 4 + 2] = floatToHalf(lut.rgb[i * 3 + 2]);
        out[i * 4 + 3] = one;
    }
    return out;
}

std::string defaultLutDir()
{
    if (const char* d = std::getenv("REFRAKT_LUT_DIR"); d && *d) return d;
    if (const char* x = std::getenv("XDG_CONFIG_HOME"); x && *x)
        return std::string(x) + "/refrakt/luts";
    if (const char* h = std::getenv("HOME"); h && *h) return std::string(h) + "/.config/refrakt/luts";
    return {};
}

std::vector<std::string> listCubeFiles(const std::string& dir)
{
    std::vector<std::string> out;
    std::error_code ec;
    if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return out;
    for (auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (!e.is_regular_file(ec)) continue;
        std::string ext = e.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(),
                       [](unsigned char c) { return char(std::tolower(c)); });
        if (ext == ".cube") out.push_back(e.path().string());
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::string resolveLutPath(int index)
{
    if (const char* p = std::getenv("REFRAKT_LUT"); p && *p) return p;
    auto files = listCubeFiles(defaultLutDir());
    if (files.empty()) return {};
    index = std::clamp(index, 0, int(files.size()) - 1);
    return files[size_t(index)];
}

}  // namespace refrakt::fx
