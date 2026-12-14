// SPDX-License-Identifier: MIT-0
// Image-file textures for .fx effects (stb_image decode + resize + format
// conversion) and the process-wide input state for mouse/key uniforms.
#include "refrakt_fx/compiler.h"

#include "effect_module.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_NO_STDIO_FALLBACK
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wdouble-promotion"
#pragma GCC diagnostic ignored "-Wcast-qual"
#pragma GCC diagnostic ignored "-Wuseless-cast"
#endif
#include "stb_image.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>

namespace fs = std::filesystem;
namespace rfx = reshadefx::effect;

namespace refrakt::fx {

// ---- texture lookup --------------------------------------------------------

// Case-insensitive lookup of a relative path below dir (exact case first).
static std::optional<fs::path> findNoCase(const fs::path& dir, const fs::path& rel) {
  std::error_code ec;
  if (fs::is_regular_file(dir / rel, ec)) return dir / rel;
  fs::path cur = dir;
  for (const auto& part : rel) {
    if (part == ".") continue;
    if (part == "..") { cur = cur.parent_path(); continue; }
    if (fs::exists(cur / part, ec)) { cur /= part; continue; }
    std::string want = part.string();
    for (auto& c : want) c = char(std::tolower(static_cast<unsigned char>(c)));
    bool found = false;
    for (auto it = fs::directory_iterator(cur, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
      std::string n = it->path().filename().string();
      for (auto& c : n) c = char(std::tolower(static_cast<unsigned char>(c)));
      if (n == want) { cur = it->path(); found = true; break; }
    }
    if (!found) return std::nullopt;
  }
  return fs::is_regular_file(cur, ec) ? std::optional<fs::path>(cur) : std::nullopt;
}

static std::string lowerStr(std::string s) {
  for (auto& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

// Below `root` (recursively): prefer a match of the whole relative path, then
// the file name (case-insensitive); nearest to the .fx file's repository first.
static std::optional<fs::path> searchBelow(const fs::path& root, const fs::path& fxFile, const fs::path& src) {
  std::error_code ec;
  if (root.empty() || !fs::is_directory(root, ec)) return std::nullopt;
  const std::string want = lowerStr(src.generic_string()), wantName = lowerStr(src.filename().string());
  std::optional<fs::path> byPath, byName;
  const auto top = [&](const fs::path& x) {
    auto r = x.lexically_relative(root);
    return r.empty() ? std::string() : r.begin()->string();
  };
  for (auto it = fs::recursive_directory_iterator(root, fs::directory_options::follow_directory_symlink |
                                                            fs::directory_options::skip_permission_denied, ec);
       !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
    if (!it->is_regular_file(ec)) continue;
    const fs::path& p = it->path();
    if (lowerStr(p.filename().string()) != wantName) continue;
    const std::string g = lowerStr(p.generic_string());
    const bool full = g.size() >= want.size() && g.compare(g.size() - want.size(), want.size(), want) == 0;
    auto better = [&](const std::optional<fs::path>& cur) {
      if (!cur) return true;
      // same top-level dir as the .fx file wins, then shorter
      const bool sameNew = top(p) == top(fxFile), sameCur = top(*cur) == top(fxFile);
      if (sameNew != sameCur) return sameNew;
      return g.size() < cur->generic_string().size();
    };
    if (full) { if (better(byPath)) byPath = p; }
    else if (better(byName)) byName = p;
  }
  return byPath ? byPath : byName;
}

std::optional<fs::path> findTextureFile(const fs::path& root, const fs::path& fxFile, std::string_view source,
                                        const std::vector<SearchPath>& extra) {
  if (source.empty()) return std::nullopt;
  std::error_code ec;
  std::string norm(source);
  std::replace(norm.begin(), norm.end(), '\\', '/');
  const fs::path src{norm};
  auto ok = [&](const fs::path& p) { return fs::is_regular_file(p, ec); };
  if (src.is_absolute()) return ok(src) ? std::optional<fs::path>(src) : std::nullopt;
  const fs::path dir = fxFile.parent_path();
  for (const fs::path& base : {dir, dir / "Textures", dir.parent_path() / "Textures", root / "Textures", root})
    if (!base.empty())
      if (auto hit = findNoCase(base, src)) return hit;
  // ReShade.ini TextureSearchPaths / [fx] texture_paths: the directory itself, then below it if recursive.
  for (const auto& sp : extra)
    if (auto hit = findNoCase(sp.dir, src)) return hit;
  if (auto hit = searchBelow(root, fxFile, src)) return hit;
  for (const auto& sp : extra)
    if (sp.recursive)
      if (auto hit = searchBelow(sp.dir, fxFile, src)) return hit;
  return std::nullopt;
}

// ---- decode / resize / convert ---------------------------------------------

namespace {

uint16_t floatToHalf(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = int32_t((x >> 23) & 0xFF) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (((x >> 23) & 0xFF) == 0xFF) return uint16_t(sign | 0x7C00u | (mant ? 0x200u : 0u));
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    mant |= 0x800000u;
    const uint32_t shift = uint32_t(14 - exp);
    uint32_t h = mant >> shift;
    if ((mant >> (shift - 1)) & 1u) ++h;
    return uint16_t(sign | h);
  }
  if (exp >= 31) return uint16_t(sign | 0x7C00u);
  uint32_t h = sign | (uint32_t(exp) << 10) | (mant >> 13);
  if (mant & 0x1000u) ++h;  // round half up
  return uint16_t(h);
}

// Bilinear resize of RGBA float pixels (sample centres aligned).
std::vector<float> resize(const std::vector<float>& src, uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh) {
  if (sw == dw && sh == dh) return src;
  std::vector<float> dst(size_t(dw) * dh * 4);
  for (uint32_t y = 0; y < dh; ++y) {
    const float fy = std::clamp((float(y) + 0.5f) * float(sh) / float(dh) - 0.5f, 0.0f, float(sh - 1));
    const uint32_t y0 = uint32_t(fy), y1 = std::min(y0 + 1, sh - 1);
    const float ty = fy - float(y0);
    for (uint32_t x = 0; x < dw; ++x) {
      const float fx = std::clamp((float(x) + 0.5f) * float(sw) / float(dw) - 0.5f, 0.0f, float(sw - 1));
      const uint32_t x0 = uint32_t(fx), x1 = std::min(x0 + 1, sw - 1);
      const float tx = fx - float(x0);
      for (int c = 0; c < 4; ++c) {
        auto at = [&](uint32_t xx, uint32_t yy) { return src[(size_t(yy) * sw + xx) * 4 + size_t(c)]; };
        const float a = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
        const float b = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
        dst[(size_t(y) * dw + x) * 4 + size_t(c)] = a + (b - a) * ty;
      }
    }
  }
  return dst;
}

bool convert(const std::vector<float>& rgba, rfx::texture_format fmt, TextureData& out, std::string* err) {
  using F = rfx::texture_format;
  uint32_t comps = 4, bytes = 1;
  switch (fmt) {
    case F::r8: comps = 1; bytes = 1; break;
    case F::rg8: comps = 2; bytes = 1; break;
    case F::rgba8: case F::unknown: comps = 4; bytes = 1; break;
    case F::r16f: comps = 1; bytes = 2; break;
    case F::rg16f: comps = 2; bytes = 2; break;
    case F::rgba16f: comps = 4; bytes = 2; break;
    case F::r32f: comps = 1; bytes = 4; break;
    case F::rg32f: comps = 2; bytes = 4; break;
    case F::rgba32f: comps = 4; bytes = 4; break;
    default:
      if (err) *err = "unsupported texture format for image files";
      return false;
  }
  const size_t n = rgba.size() / 4;
  out.bytesPerPixel = comps * bytes;
  out.bytes.resize(n * out.bytesPerPixel);
  uint8_t* d = out.bytes.data();
  for (size_t i = 0; i < n; ++i)
    for (uint32_t c = 0; c < comps; ++c) {
      const float v = rgba[i * 4 + c];
      if (bytes == 1) *d++ = uint8_t(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
      else if (bytes == 2) { const uint16_t h = floatToHalf(v); std::memcpy(d, &h, 2); d += 2; }
      else { std::memcpy(d, &v, 4); d += 4; }
    }
  return true;
}

}  // namespace

bool loadTextureMemory(const uint8_t* data, size_t size, const rfx::texture_desc& want, TextureData& out,
                       std::string* err) {
  int w = 0, h = 0, n = 0;
  std::vector<float> px;
  if (stbi_is_hdr_from_memory(data, int(size))) {
    float* f = stbi_loadf_from_memory(data, int(size), &w, &h, &n, 4);
    if (!f) { if (err) *err = stbi_failure_reason(); return false; }
    px.assign(f, f + size_t(w) * size_t(h) * 4);
    stbi_image_free(f);
  } else {
    unsigned char* p = stbi_load_from_memory(data, int(size), &w, &h, &n, 4);
    if (!p) { if (err) *err = stbi_failure_reason() ? stbi_failure_reason() : "decode failed"; return false; }
    px.resize(size_t(w) * size_t(h) * 4);
    for (size_t i = 0; i < px.size(); ++i) px[i] = float(p[i]) / 255.0f;
    stbi_image_free(p);
  }
  const uint32_t tw = std::max(1u, want.width);
  const uint32_t th = want.type == rfx::texture_type::texture_1d ? 1u : std::max(1u, want.height);
  const uint32_t td = want.type == rfx::texture_type::texture_3d ? std::max<uint32_t>(1u, want.depth) : 1u;
  // 3D: a horizontal strip of td slices -> resize to (tw*td) x th, then reorder slice-major.
  std::vector<float> r = resize(px, uint32_t(w), uint32_t(h), tw * td, th);
  if (td > 1) {
    std::vector<float> s(r.size());
    for (uint32_t z = 0; z < td; ++z)
      for (uint32_t y = 0; y < th; ++y)
        std::memcpy(&s[((size_t(z) * th + y) * tw) * 4], &r[(size_t(y) * tw * td + size_t(z) * tw) * 4],
                    size_t(tw) * 4 * sizeof(float));
    r.swap(s);
  }
  out.width = tw;
  out.height = th;
  out.depth = td;
  return convert(r, want.format, out, err);
}

void neutralTexture(const rfx::texture_desc& want, std::string_view name, std::string_view source,
                    TextureData& out) {
  const uint32_t tw = std::max(1u, want.width);
  const uint32_t th = want.type == rfx::texture_type::texture_1d ? 1u : std::max(1u, want.height);
  const uint32_t td = want.type == rfx::texture_type::texture_3d ? std::max<uint32_t>(1u, want.depth) : 1u;
  const std::string n = lowerStr(std::string(name) + " " + std::string(source));
  std::vector<float> px(size_t(tw) * th * td * 4, 0.0f);
  // LUT strip: width = N*N tiles of N x N (red across a tile, green down,
  // blue = tile index); MultiLUT stacks several strips vertically.
  uint32_t N = uint32_t(std::lround(std::sqrt(double(tw))));
  const bool lut2d = td == 1 && N > 1 && N * N == tw && th % N == 0 && n.find("lut") != std::string::npos;
  const bool lut3d = td > 1;
  const bool mask = n.find("mask") != std::string::npos;
  for (uint32_t z = 0; z < td; ++z)
    for (uint32_t y = 0; y < th; ++y)
      for (uint32_t x = 0; x < tw; ++x) {
        float* p = &px[((size_t(z) * th + y) * tw + x) * 4];
        if (lut2d) {
          p[0] = float(x % N) / float(N - 1);
          p[1] = float(y % N) / float(N - 1);
          p[2] = float(x / N) / float(N - 1);
          p[3] = 1.0f;
        } else if (lut3d) {
          p[0] = tw > 1 ? float(x) / float(tw - 1) : 0.0f;
          p[1] = th > 1 ? float(y) / float(th - 1) : 0.0f;
          p[2] = float(z) / float(td - 1);
          p[3] = 1.0f;
        } else if (mask) {
          p[0] = p[1] = p[2] = p[3] = 1.0f;
        }
      }
  out.width = tw;
  out.height = th;
  out.depth = td;
  if (!convert(px, want.format, out, nullptr)) {  // integer formats etc.: zeros
    out.bytesPerPixel = 4;
    out.bytes.assign(size_t(tw) * th * td * 4, 0);
  }
}

bool loadTextureFile(const fs::path& file, const rfx::texture_desc& want, TextureData& out, std::string* err) {
  std::ifstream f(file, std::ios::binary);
  if (!f) { if (err) *err = "cannot open " + file.string(); return false; }
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string s = ss.str();
  if (s.size() > (size_t(1) << 30)) { if (err) *err = "image file too large"; return false; }
  return loadTextureMemory(reinterpret_cast<const uint8_t*>(s.data()), s.size(), want, out, err);
}

// ---- input state -----------------------------------------------------------

namespace {
std::mutex g_inputMutex;
InputState g_input, g_snapshot;
uint64_t g_snapshotFrame = ~uint64_t(0);
}  // namespace

void setInputState(const InputState& s) {
  std::lock_guard<std::mutex> l(g_inputMutex);
  const float wheel = g_input.wheelDelta;
  g_input = s;
  g_input.wheelDelta += wheel;
}

InputState inputState(uint64_t frameIndex) {
  std::lock_guard<std::mutex> l(g_inputMutex);
  if (frameIndex != g_snapshotFrame) {  // first caller this frame takes the snapshot
    g_snapshot = g_input;
    g_input.wheelDelta = 0;
    g_snapshotFrame = frameIndex;
  }
  return g_snapshot;
}

void addMouseWheel(float steps) {
  std::lock_guard<std::mutex> l(g_inputMutex);
  g_input.wheelDelta += steps;
}

}  // namespace refrakt::fx
