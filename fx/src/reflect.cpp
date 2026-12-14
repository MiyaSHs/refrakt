// SPDX-License-Identifier: MIT-0
#include "refrakt_fx/compiler.h"

#include "effect_module.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <ctime>

namespace refrakt::fx {

using reshadefx::effect::annotation;
using reshadefx::effect::effect_module;

static const annotation* findAnno(const std::vector<annotation>& a, std::string_view key) {
  for (const auto& x : a)
    if (x.name == key) return &x;
  return nullptr;
}

static float annoFloat(const annotation& a, unsigned comp = 0) {
  const unsigned c = a.type.components() > comp ? comp : 0;
  if (a.type.is_floating_point()) return a.value.as_float[c];
  if (a.type.is_signed()) return static_cast<float>(a.value.as_int[c]);
  return static_cast<float>(a.value.as_uint[c]);
}

static std::string annoString(const std::vector<annotation>& a, std::string_view key) {
  const annotation* x = findAnno(a, key);
  return x && x->type.is_string() ? x->value.string_data : std::string();
}

std::string annotationString(const effect_module& m, size_t i, std::string_view key) {
  return i < m.uniforms.size() ? annoString(m.uniforms[i].annotations, key) : std::string();
}

static BaseType baseOf(const reshadefx::type& t) {
  if (t.is_boolean()) return BaseType::Bool;
  if (t.is_floating_point()) return BaseType::Float;
  if (t.is_signed()) return BaseType::Int;
  return BaseType::Uint;
}

void UniformBlock::writeScalar(uint32_t offset, BaseType base, float v) {
  if (offset + 4 > data_.size()) return;
  uint8_t* p = data_.data() + offset;
  switch (base) {
    case BaseType::Float: std::memcpy(p, &v, 4); break;
    case BaseType::Int: { int32_t i = static_cast<int32_t>(std::lround(v)); std::memcpy(p, &i, 4); break; }
    case BaseType::Uint: { uint32_t u = v <= 0 ? 0u : static_cast<uint32_t>(std::lround(v)); std::memcpy(p, &u, 4); break; }
    case BaseType::Bool: { uint32_t u = v != 0.0f ? 1u : 0u; std::memcpy(p, &u, 4); break; }
  }
}

void UniformBlock::build(const effect_module& m, const std::string&) {
  data_.assign((m.total_uniform_size + 15u) & ~15u, 0);
  params_.clear();
  specials_.clear();

  for (const auto& u : m.uniforms) {
    const auto& t = u.type;
    if (!t.is_numeric()) continue;
    const BaseType base = baseOf(t);

    // Initial value.
    if (u.has_initializer_value) {
      if (t.is_array()) {
        const uint32_t stride = t.is_matrix() ? t.rows * 16u : ((t.rows * 4u + 15u) & ~15u);
        for (uint32_t e = 0; e < t.array_length && e < u.initializer_value.array_data.size(); ++e)
          for (uint32_t c = 0; c < t.rows && c < 4; ++c) {
            const auto& cv = u.initializer_value.array_data[e];
            std::memcpy(data_.data() + std::min<size_t>(u.offset + e * stride + c * 4, data_.size() - 4), &cv.as_uint[c], 4);
          }
      } else if (t.is_matrix()) {
        for (uint32_t r = 0; r < t.rows; ++r)
          for (uint32_t c = 0; c < t.cols; ++c)
            if (u.offset + r * 16 + c * 4 + 4 <= data_.size())
              std::memcpy(data_.data() + u.offset + r * 16 + c * 4, &u.initializer_value.as_uint[r * t.cols + c], 4);
      } else {
        for (uint32_t c = 0; c < t.rows; ++c)
          if (u.offset + c * 4 + 4 <= data_.size()) {
            uint32_t v = u.initializer_value.as_uint[c];
            if (base == BaseType::Bool) v = v ? 1u : 0u;
            std::memcpy(data_.data() + u.offset + c * 4, &v, 4);
          }
      }
    }

    const std::string src = annoString(u.annotations, "source");
    if (!src.empty()) {
      SpecialUniform s;
      s.offset = u.offset;
      s.components = t.rows;
      s.base = base;
      if (src == "timer") s.source = Source::Timer;
      else if (src == "frametime") s.source = Source::FrameTime;
      else if (src == "framecount") s.source = Source::FrameCount;
      else if (src == "date") s.source = Source::Date;
      else if (src == "random") {
        // ReShade: integer in [min, max] (both inclusive), default max RAND_MAX (32767 on Windows).
        s.source = Source::Random;
        s.max = 32767;
        if (auto* a = findAnno(u.annotations, "min")) s.min = std::trunc(annoFloat(*a));
        if (auto* a = findAnno(u.annotations, "max")) s.max = std::trunc(annoFloat(*a));
      } else if (src == "pingpong") {
        s.source = Source::PingPong;
        s.min = 0; s.max = 1;
        if (auto* a = findAnno(u.annotations, "min")) s.min = annoFloat(*a);
        if (auto* a = findAnno(u.annotations, "max")) s.max = annoFloat(*a);
        if (auto* a = findAnno(u.annotations, "step")) { s.step0 = annoFloat(*a, 0); s.step1 = annoFloat(*a, 1); }
        if (auto* a = findAnno(u.annotations, "smoothing")) s.smoothing = annoFloat(*a);
        // ReShade keeps the state in the uniform itself: (value, direction),
        // starting from the initializer (0, 0 = rising).
        float init[2] = {0, 0};
        if (u.has_initializer_value && base == BaseType::Float)
          for (uint32_t c = 0; c < 2 && c < t.rows; ++c) init[c] = u.initializer_value.as_float[c];
        s.state0 = init[0];
        s.state1 = init[1] < 0 ? -1.0f : 1.0f;
      } else if (src == "overlay_open") s.source = Source::OverlayOpen;
      else if (src == "bufready_depth") s.source = Source::BufReadyDepth;
      else if (src == "mousepoint") s.source = Source::MousePoint;
      else if (src == "mousedelta") s.source = Source::MouseDelta;
      else if (src == "mousebutton" || src == "key") {
        s.source = src == "key" ? Source::Key : Source::MouseButton;
        if (auto* a = findAnno(u.annotations, "keycode")) s.keycode = static_cast<uint32_t>(std::max(0.0f, annoFloat(*a)));
        const std::string mode = annoString(u.annotations, "mode");
        s.mode = mode == "press" ? InputMode::Press : mode == "toggle" ? InputMode::Toggle : InputMode::Held;
        if (auto* a = findAnno(u.annotations, "toggle"); a && annoFloat(*a) != 0) s.mode = InputMode::Toggle;
      } else if (src == "mousewheel") {
        s.source = Source::MouseWheel;
        auto* lo = findAnno(u.annotations, "min");
        auto* hi = findAnno(u.annotations, "max");
        if (lo && hi) { s.min = annoFloat(*lo); s.max = annoFloat(*hi); s.hasWheelRange = true; }
      } else if (src == "overlay_active" || src == "overlay_hovered" || src == "screenshot" ||
                 src == "ui_open" || src == "freepie") s.source = Source::Zero;
      else s.source = Source::Unsupported;  // stays at initializer/zero
      specials_.push_back(s);
      continue;
    }

    if (t.is_matrix() || t.is_array() || t.rows > 4) continue;

    const std::string uiType = annoString(u.annotations, "ui_type");
    std::string label = annoString(u.annotations, "ui_label");
    if (label.empty()) label = u.name;
    const bool color = uiType == "color";
    static const char* comps = "xyzw";
    for (uint32_t c = 0; c < t.rows; ++c) {
      FxParam p;
      p.name = t.rows == 1 ? u.name : u.name + "." + comps[c];
      p.label = t.rows == 1 ? label : label + " (" + comps[c] + ")";
      p.offset = u.offset + c * 4;
      p.base = base;
      if (base == BaseType::Bool) p.kind = FxParam::Bool;
      else if (color) p.kind = FxParam::Color;
      else if (base == BaseType::Float) p.kind = FxParam::Float;
      else p.kind = FxParam::Int;

      float def = 0;
      std::memcpy(&def, data_.data() + std::min<size_t>(p.offset, data_.size() - 4), 4);
      if (base == BaseType::Int) { int32_t i; std::memcpy(&i, &def, 4); def = static_cast<float>(i); }
      else if (base == BaseType::Uint || base == BaseType::Bool) { uint32_t v; std::memcpy(&v, &def, 4); def = static_cast<float>(v); }
      p.def = def;

      p.min = 0;
      p.max = base == BaseType::Bool ? 1.0f : (color ? 1.0f : std::max(1.0f, def));
      if (auto* a = findAnno(u.annotations, "ui_min")) p.min = annoFloat(*a, c);
      if (auto* a = findAnno(u.annotations, "ui_max")) p.max = annoFloat(*a, c);
      if (!findAnno(u.annotations, "ui_max") && p.kind == FxParam::Int) {
        const std::string items = annoString(u.annotations, "ui_items");
        if (!items.empty()) {
          size_t n = static_cast<size_t>(std::count(items.begin(), items.end(), '\0'));
          if (items.back() != '\0') ++n;
          p.max = static_cast<float>(n ? n - 1 : 0);
        } else {
          p.max = std::max(p.def, 10.0f);
        }
      }
      params_.push_back(std::move(p));
    }
  }
}

bool UniformBlock::setParam(std::string_view name, float value) {
  for (const auto& p : params_)
    if (p.name == name) {
      writeScalar(p.offset, p.base, value);
      return true;
    }
  // refrakt.ini keys are lower-cased by the config parser: fall back to a
  // case-insensitive match.
  auto ieq = [](std::string_view a, std::string_view b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
             return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
           });
  };
  for (const auto& p : params_)
    if (ieq(p.name, name)) {
      writeScalar(p.offset, p.base, value);
      return true;
    }
  return false;
}

std::optional<float> UniformBlock::getParam(std::string_view name) const {
  for (const auto& p : params_)
    if (p.name == name && p.offset + 4 <= data_.size()) {
      const uint8_t* d = data_.data() + p.offset;
      switch (p.base) {
        case BaseType::Float: { float f; std::memcpy(&f, d, 4); return f; }
        case BaseType::Int: { int32_t i; std::memcpy(&i, d, 4); return static_cast<float>(i); }
        default: { uint32_t u; std::memcpy(&u, d, 4); return static_cast<float>(u); }
      }
    }
  return std::nullopt;
}

void UniformBlock::update(const FrameInputs& in) {
  static const InputState kReleased{};
  const InputState& io = in.input ? *in.input : kReleased;
  const float mdx = haveMouse_ ? io.mouseX - lastMouseX_ : 0.0f;
  const float mdy = haveMouse_ ? io.mouseY - lastMouseY_ : 0.0f;
  lastMouseX_ = io.mouseX;
  lastMouseY_ = io.mouseY;
  haveMouse_ = in.input != nullptr;
  auto boolInput = [&](SpecialUniform& s, bool down) {
    bool v = down;
    if (s.mode == InputMode::Press) v = down && !s.prevDown;
    else if (s.mode == InputMode::Toggle) {
      if (down && !s.prevDown) s.toggled = !s.toggled;
      v = s.toggled;
    }
    s.prevDown = down;
    writeScalar(s.offset, s.base, v ? 1.0f : 0.0f);
  };
  for (auto& s : specials_) {
    switch (s.source) {
      // ReShade: milliseconds since the runtime started, as float (no wrap).
      case Source::Timer: writeScalar(s.offset, s.base, static_cast<float>(in.timeSeconds * 1000.0)); break;
      case Source::FrameTime: writeScalar(s.offset, s.base, static_cast<float>(in.deltaSeconds * 1000.0)); break;
      case Source::FrameCount:
        if (s.base == BaseType::Bool) writeScalar(s.offset, s.base, in.frameIndex % 2 == 0 ? 1.0f : 0.0f);
        else if (s.base == BaseType::Float) writeScalar(s.offset, s.base, static_cast<float>(in.frameIndex % 16777216ull));
        else {
          const uint32_t v = static_cast<uint32_t>(in.frameIndex);
          if (s.offset + 4 <= data_.size()) std::memcpy(data_.data() + s.offset, &v, 4);
        }
        break;
      case Source::Date: {
        const std::time_t now = std::time(nullptr);
        std::tm tm{};
        localtime_r(&now, &tm);
        const float v[4] = {static_cast<float>(tm.tm_year + 1900), static_cast<float>(tm.tm_mon + 1),
                            static_cast<float>(tm.tm_mday),
                            static_cast<float>(tm.tm_hour * 3600 + tm.tm_min * 60 + tm.tm_sec)};
        for (uint32_t c = 0; c < s.components && c < 4; ++c) writeScalar(s.offset + c * 4, s.base, v[c]);
        break;
      }
      case Source::Random: {
        // min + rand() % (|max - min| + 1), one value per component.
        const double range = std::fabs(double(s.max) - double(s.min)) + 1.0;
        for (uint32_t c = 0; c < s.components && c < 4; ++c) {
          rng_ ^= rng_ << 13; rng_ ^= rng_ >> 17; rng_ ^= rng_ << 5;
          const double r = double(s.min) + std::fmod(double(rng_), range);
          writeScalar(s.offset + c * 4, s.base, static_cast<float>(r));
        }
        break;
      }
      case Source::PingPong: {
        // ReShade runtime.cpp: a random step in [step.x, step.y] when step.y != 0,
        // slowed down by `smoothing` near the ends, at least 0.05 units/s.
        const float dt = static_cast<float>(in.deltaSeconds);
        float inc = s.step0;
        if (s.step1 != 0.0f) {
          rng_ ^= rng_ << 13; rng_ ^= rng_ >> 17; rng_ ^= rng_ << 5;
          inc = s.step0 + std::fmod(static_cast<float>(rng_ % 32768u), s.step1 - s.step0 + 1.0f);
        }
        float v = s.state0;
        if (s.state1 >= 0) {
          inc = std::max(inc - std::max(0.0f, s.smoothing - (s.max - v)), 0.05f) * dt;
          if ((v += inc) >= s.max) { v = s.max; s.state1 = -1; }
        } else {
          inc = std::max(inc - std::max(0.0f, s.smoothing - (v - s.min)), 0.05f) * dt;
          if ((v -= inc) <= s.min) { v = s.min; s.state1 = 1; }
        }
        s.state0 = v;
        writeScalar(s.offset, s.base, v);
        if (s.components > 1) writeScalar(s.offset + 4, s.base, s.state1);
        break;
      }
      case Source::OverlayOpen: writeScalar(s.offset, s.base, 0); break;
      case Source::BufReadyDepth: writeScalar(s.offset, s.base, in.depthAvailable ? 1.0f : 0.0f); break;
      case Source::MousePoint:
        writeScalar(s.offset, s.base, io.mouseX);
        if (s.components > 1) writeScalar(s.offset + 4, s.base, io.mouseY);
        break;
      case Source::MouseDelta:
        writeScalar(s.offset, s.base, mdx);
        if (s.components > 1) writeScalar(s.offset + 4, s.base, mdy);
        break;
      case Source::MouseButton: boolInput(s, s.keycode < 5 && io.mouse[s.keycode]); break;
      case Source::Key: boolInput(s, s.keycode < 256 && io.keys[s.keycode]); break;
      case Source::MouseWheel: {
        s.wheel += io.wheelDelta;
        if (s.hasWheelRange) s.wheel = std::clamp(s.wheel, std::min(s.min, s.max), std::max(s.min, s.max));
        writeScalar(s.offset, s.base, s.wheel);
        if (s.components > 1) writeScalar(s.offset + 4, s.base, io.wheelDelta);
        break;
      }
      case Source::Zero:
        for (uint32_t c = 0; c < s.components && c < 4; ++c) writeScalar(s.offset + c * 4, s.base, 0.0f);
        break;
      default: break;
    }
  }
}

bool techniqueUsesDepth(const effect_module& m, const std::string& technique) {
  for (const auto& t : m.techniques) {
    if (t.name != technique) continue;
    for (const auto& p : t.passes)
      for (const auto& b : p.texture_bindings) {
        if (b.index >= m.samplers.size()) continue;
        const auto& texName = m.samplers[b.index].texture_name;
        for (const auto& tex : m.textures)
          if (tex.unique_name == texName && tex.semantic == "DEPTH") return true;
      }
  }
  return false;
}

}  // namespace refrakt::fx
