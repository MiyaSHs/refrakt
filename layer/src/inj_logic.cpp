// SPDX-License-Identifier: MIT-0
#include "inj_logic.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_set>

namespace refrakt::layer::inj {

bool isDepthFormat(VkFormat f) {
  switch (f) {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT: return true;
    default: return false;
  }
}

bool hasStencil(VkFormat f) {
  return f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT ||
         f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

VkImageAspectFlags fullAspect(VkFormat f) {
  if (!isDepthFormat(f)) return VK_IMAGE_ASPECT_COLOR_BIT;
  return VK_IMAGE_ASPECT_DEPTH_BIT | (hasStencil(f) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
}

VkImageAspectFlags barrierAspect(VkFormat f, VkImageLayout l) {
  if (!isDepthFormat(f)) return VK_IMAGE_ASPECT_COLOR_BIT;
  switch (l) {
    case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
    case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL: return VK_IMAGE_ASPECT_DEPTH_BIT;
    case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
    case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL: return VK_IMAGE_ASPECT_STENCIL_BIT;
    default: return fullAspect(f);
  }
}

int pickMainDepth(const std::vector<DepthCandidate>& c, uint32_t scW, uint32_t scH, const PickParams& p) {
  if (!scW || !scH) return -1;
  const double scArea = double(scW) * scH, scAspect = double(scW) / scH;
  std::vector<int> ok;
  uint32_t best = 0;
  for (size_t i = 0; i < c.size(); ++i) {
    const auto& d = c[i];
    if (!d.is2D || d.layers != 1 || !d.width || !d.height || !d.draws || !isDepthFormat(d.format)) continue;
    const double area = double(d.width) * d.height / scArea;
    const double aspect = (double(d.width) / d.height) / scAspect;
    if (area < p.minArea || area > p.maxArea || aspect < p.minAspect || aspect > p.maxAspect) continue;
    ok.push_back(int(i));
    best = std::max(best, d.draws);
  }
  int pick = -1;
  const double floor = best * p.floorFrac;
  for (int i : ok) {
    const auto& d = c[size_t(i)];
    if (d.draws < floor) continue;
    if (pick < 0) { pick = i; continue; }
    const auto& b = c[size_t(pick)];
    if (d.draws > b.draws || (d.draws == b.draws && uint64_t(d.width) * d.height > uint64_t(b.width) * b.height))
      pick = i;
  }
  return pick;
}

static float percentile(std::vector<float> v, double q) {
  if (v.empty()) return 0;
  size_t k = size_t(std::clamp(q, 0.0, 1.0) * double(v.size() - 1) + 0.5);
  std::nth_element(v.begin(), v.begin() + long(k), v.end());
  return v[k];
}

bool isFlat(const float* v, size_t n) {
  if (n == 0) return true;
  std::vector<float> s(v, v + n);
  const float lo = percentile(s, 0.01), hi = percentile(s, 0.99);
  if (hi - lo <= 1e-6f) return true;
  std::unordered_set<float> u;
  for (size_t i = 0; i < n && u.size() < 64; ++i) u.insert(v[i]);
  // The probe has only ~2300 samples (the ingest test uses 1/16 of the frame), so
  // the unique-count floor is scaled down accordingly.
  return u.size() < std::min<size_t>(64, std::max<size_t>(8, n / 36));
}

ZStats analyseZ(const float* z, size_t n) {
  ZStats s;
  s.flat = isFlat(z, n);
  if (s.flat) return s;
  size_t n0 = 0, n1 = 0;
  std::vector<float> inner;
  inner.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (z[i] <= 0.0f) ++n0;
    else if (z[i] >= 1.0f) ++n1;
    else inner.push_back(z[i]);
  }
  if (double(n0 + n1) > double(n) * 0.002) s.farVote = n0 > n1 ? 1 : 0;
  s.median = inner.empty() ? 0.5f : percentile(inner, 0.5);
  return s;
}

void ReversedZDetector::add(const ZStats& s) {
  if (s.flat) return;
  hist_.push_back(s);
  while (hist_.size() > 30) hist_.pop_front();
  size_t votes = 0, rev = 0;
  std::vector<float> med;
  for (auto& h : hist_) {
    if (h.farVote >= 0) {
      ++votes;
      rev += size_t(h.farVote);
    }
    med.push_back(h.median);
  }
  if (votes) reversed_ = rev * 2 > votes;
  else reversed_ = percentile(med, 0.5) < 0.5f;
  decided_ = true;
}

float disparityScale(const float* z, size_t n, bool reversed) {
  std::vector<float> d;
  d.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    const float v = reversed ? z[i] : 1.0f - z[i];
    if (v > 0.0f && v < 1.0f && std::isfinite(v)) d.push_back(v);
  }
  if (d.size() < 16) return 1.0f;
  const float p = percentile(std::move(d), 0.99);
  return p > 1e-6f ? std::clamp(1.0f / p, 1.0f, 1e4f) : 1.0f;
}

AffineFit fitAffine(const float* x, const float* y, size_t n) {
  AffineFit f;
  double sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
  size_t m = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!(x[i] > 0.0f) || !std::isfinite(x[i]) || !std::isfinite(y[i])) continue;
    sx += x[i];
    sy += y[i];
    sxx += double(x[i]) * x[i];
    sxy += double(x[i]) * y[i];
    syy += double(y[i]) * y[i];
    ++m;
  }
  f.n = m;
  if (m < 16) return f;
  const double vx = sxx - sx * sx / double(m), cxy = sxy - sx * sy / double(m), vy = syy - sy * sy / double(m);
  if (vx <= 1e-12) return f;
  f.a = cxy / vx;
  f.b = (sy - f.a * sx) / double(m);
  f.r2 = vy > 1e-12 ? (cxy * cxy) / (vx * vy) : 0.0;
  f.ok = true;
  return f;
}

CalibMap calibMap(const AffineFit& f, float scale, double ageSec) {
  CalibMap m;
  if (!f.ok || f.r2 < kCalibMinR2 || !(f.a > 1e-6) || !(scale > 0.0f) || !(ageSec >= 0) || ageSec > kCalibMaxAgeSec ||
      !std::isfinite(f.b))
    return m;
  m.k = float(double(scale) / f.a);
  m.c = float(-double(scale) * f.b / f.a);
  m.ok = std::isfinite(m.k) && std::isfinite(m.c);
  return m;
}

std::string recordFileName(int frame, const char* tag) {
  char b[64];
  std::snprintf(b, sizeof b, "f%06d.%s.raw", frame, tag);
  return b;
}

namespace {
std::string jsonEsc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if (static_cast<unsigned char>(c) >= 0x20) o += c;
  }
  return o;
}
}  // namespace

std::string recordJson(const RecordMeta& m) {
  char b[1024];
  const std::string cf = recordFileName(m.frame, "color"), df = recordFileName(m.frame, "depth");
  std::snprintf(b, sizeof b,
                "{\"frame\":%d,\"t\":%.4f,\"present\":%llu,\"clip\":%d,\"dropped\":%llu,\"depth_copies\":%llu,"
                "\"colorspace\":%d,"
                "\"color\":{\"file\":\"%s\",\"w\":%u,\"h\":%u,\"format\":%d,\"same_frame_as_depth\":true},"
                "\"depth\":{\"file\":\"%s\",\"w\":%u,\"h\":%u,\"format\":%d,\"draws\":%u,"
                "\"src_format\":%d,\"samples\":%u,\"render_w\":%u,\"render_h\":%u,\"resolved\":true},"
                "\"layer_reversed_z\":%s",
                m.frame, m.t, (unsigned long long)m.present, m.clip, (unsigned long long)m.dropped,
                (unsigned long long)m.depthCopies, m.colorspace, cf.c_str(), m.cw, m.ch, m.colorFormat, df.c_str(),
                m.dw, m.dh, m.depthFormat, m.draws, m.srcDepthFormat, m.samples, m.renderW, m.renderH,
                m.reversedGuess < 0 ? "null" : (m.reversedGuess ? "true" : "false"));
  std::string s = b;
  if (m.preUiK >= 0) {
    // same size/format as "color", taken before the game's UI draws (injector pre-UI grab,
    // validated against the final frame); the scene may still be before late grading passes
    std::snprintf(b, sizeof b, ",\"preui\":{\"file\":\"%s\",\"w\":%u,\"h\":%u,\"format\":%d,\"boundary\":%d}",
                  recordFileName(m.frame, "preui").c_str(), m.cw, m.ch, m.colorFormat, m.preUiK);
    s += b;
  }
  for (const char* kind : {"mv", "gbuf"}) {
    std::string arr;
    for (const RecTarget& t : m.targets) {
      if (t.kind != kind) continue;
      std::snprintf(b, sizeof b,
                    "{\"index\":%d,\"file\":\"%s\",\"w\":%u,\"h\":%u,\"format\":%d,\"score\":%.2f,\"id\":%llu,"
                    "\"copies\":%u,\"reasons\":\"",
                    t.index, jsonEsc(t.file).c_str(), t.w, t.h, t.format, t.score, (unsigned long long)t.id,
                    t.copies);
      if (!arr.empty()) arr += ',';
      arr += b;
      arr += jsonEsc(t.reasons);
      arr += "\"}";
    }
    if (!arr.empty()) s += std::string(",\"") + (kind[0] == 'm' ? "mv" : "gbuffer") + "\":[" + arr + "]";
  }
  if (m.hasViewProj) {  // engine camera: clip-from-world rows (cam_logic.h)
    s += ",\"viewproj\":[";
    for (int i = 0; i < 16; ++i) {
      char b[32];
      std::snprintf(b, sizeof b, "%s%.9g", i ? "," : "", double(m.viewProj[i]));
      s += b;
    }
    s += "]";
  }
  s += "}\n";
  return s;
}

// ---- motion vectors -------------------------------------------------------------

double mvFormatPrior(VkFormat f) {
  switch (f) {
    case VK_FORMAT_R16G16_SFLOAT: return 3.0;  // DLSS/FSR/TSR inputs, most engines
    case VK_FORMAT_R16G16_UNORM:               // UE4 G16R16 (encoded)
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R32G32_SFLOAT: return 2.5;
    case VK_FORMAT_R16G16_UINT:  // typeless storage (vkd3d)
    case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R32G32_UINT: return 1.0;
    case VK_FORMAT_R16G16B16A16_UNORM: return 1.5;  // UE5 velocity with encoded depth
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8_SNORM: return 0.5;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return 0.0;  // HDR colour too: needs strong evidence
    default: return -1.0;
  }
}

uint32_t rawTexelBytes(VkFormat f) {
  switch (f) {
    case VK_FORMAT_R8_UNORM:
    case VK_FORMAT_R8_SNORM:
    case VK_FORMAT_R8_UINT: return 1;
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8_SNORM:
    case VK_FORMAT_R8G8_UINT:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_UINT: return 2;
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    case VK_FORMAT_A2B10G10R10_UINT_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: return 4;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R16G16B16A16_UNORM:
    case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R32G32_UINT: return 8;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_R32G32B32A32_UINT: return 16;
    default: return 0;
  }
}

MvScore scoreMv(const MvCandidate& c, uint32_t depthW, uint32_t depthH, uint32_t scW, uint32_t scH) {
  MvScore s;
  const double prior = mvFormatPrior(c.format);
  if (prior < 0 || c.samples > 1 || !c.width || !c.height) return s;
  std::string r;
  auto why = [&](const char* w) {
    if (!r.empty()) r += ',';
    r += w;
  };
  double v = prior;
  char fb[32];
  std::snprintf(fb, sizeof fb, "fmt%d+%.1f", int(c.format), prior);
  why(fb);
  if (depthW && c.width == depthW && c.height == depthH) {
    v += 2.0;
    why("depth-size");
  } else if (c.width == scW && c.height == scH) {
    v += 0.5;
    why("display-size");
  } else {
    return s;
  }
  const MvUse& u = c.use;
  if (u.attachWritesWithDepth) {
    v += 3.0;
    why("drawn-with-main-depth");
  } else if (u.attachWrites) {
    v += 1.0;
    why("drawn");
  }
  if (u.shaderWrites) {
    v += 1.0;
    why("shader-written");
  }
  if (!u.attachWrites && !u.shaderWrites) {
    v -= 2.0;
    why("no-write-seen");
  }
  if (u.readsWithDepth) {
    v += 3.0;
    why("read-with-main-depth");
  } else if (u.reads) {
    v += 0.5;
    why("read");
  }
  if (u.attachWrites > 3) {
    v -= std::min(3.0, 0.5 * double(u.attachWrites - 3));
    why("many-passes");
  }
  // Four-channel formats are mostly colour: only with the TAA/geometry signature.
  const bool fourCh = c.format == VK_FORMAT_R16G16B16A16_SFLOAT || c.format == VK_FORMAT_R16G16B16A16_UNORM;
  if (fourCh && !u.readsWithDepth && !u.attachWritesWithDepth) return s;
  s.score = v;
  s.reasons = r;
  s.ok = true;
  return s;
}

const std::vector<MvTracker::Pick>& MvTracker::update(const std::vector<MvCandidate>& c, uint32_t depthW,
                                                      uint32_t depthH, uint32_t scW, uint32_t scH) {
  for (auto& p : ents_) p.second.missing++;
  for (const MvCandidate& x : c) {
    const MvScore s = scoreMv(x, depthW, depthH, scW, scH);
    if (!s.ok) continue;
    auto it = std::find_if(ents_.begin(), ents_.end(), [&](auto& p) { return p.first == x.id; });
    if (it == ents_.end()) {
      ents_.push_back({x.id, Ent{s.score * 0.5, s.reasons, 0}});
    } else {
      it->second.ema = it->second.ema * 0.7 + s.score * 0.3;
      it->second.reasons = s.reasons;
      it->second.missing = 0;
    }
  }
  for (auto& p : ents_)
    if (p.second.missing) p.second.ema *= 0.85;  // not used this frame
  ents_.erase(std::remove_if(ents_.begin(), ents_.end(), [](auto& p) { return p.second.missing > 120; }),
              ents_.end());
  // rank: current picks get a small bonus against flapping
  std::vector<std::pair<double, size_t>> rank;
  for (size_t i = 0; i < ents_.size(); ++i) {
    const uint64_t id = ents_[i].first;
    const Ent& e = ents_[i].second;
    if (e.ema < min_) continue;
    const bool cur = std::any_of(picks_.begin(), picks_.end(), [&](const Pick& p) { return p.id == id; });
    rank.push_back({e.ema + (cur ? 0.75 : 0.0), i});
  }
  std::sort(rank.begin(), rank.end(), [&](auto& a, auto& b) {
    return a.first != b.first ? a.first > b.first : ents_[a.second].first < ents_[b.second].first;
  });
  picks_.clear();
  for (size_t i = 0; i < rank.size() && i < k_; ++i) {
    const auto& p = ents_[rank[i].second];
    picks_.push_back({p.first, p.second.ema, p.second.reasons});
  }
  return picks_;
}

bool ClipGate::decide(bool want, uint32_t freeSlots) {
  if (!want && !left) return false;
  if (!left) {
    if (freeSlots < std::max(1u, burst)) {
      ++dropped;
      return false;
    }
    left = std::max(1u, burst);
  }
  if (!freeSlots) {
    ++dropped;
    left = 0;
    return false;
  }
  --left;
  return true;
}

uint32_t colorBytes(VkFormat f) {
  switch (f) {
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return 4;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R16G16B16A16_UNORM: return 8;
    default: return 0;
  }
}

DepthPick depthFallbackPick(bool engine, bool calibrated, bool model, uint64_t missingPresents) {
  if (engine) return DepthPick::Engine;
  if (calibrated) return DepthPick::Calibrated;
  if (model && missingPresents >= kDepthRawFallbackPresents) return DepthPick::Model;
  return DepthPick::None;
}

VkRect2D viewportRect(const VkViewport& v) {
  const float x0 = std::min(v.x, v.x + v.width), x1 = std::max(v.x, v.x + v.width);
  const float y0 = std::min(v.y, v.y + v.height), y1 = std::max(v.y, v.y + v.height);
  // Offsets round half DOWN: DXVK's D3D9 half-pixel convention puts the viewport at +0.5 px,
  // and the game's colour carries the same shift, so 0.5 means pixel 0 (identity), not 1.
  const int32_t ix0 = int32_t(std::lround(x0 - 0.499f)), iy0 = int32_t(std::lround(y0 - 0.499f));
  VkRect2D r{};
  r.offset = {ix0, iy0};
  r.extent = {uint32_t(std::max(0L, std::lround(x1 - x0))), uint32_t(std::max(0L, std::lround(y1 - y0)))};
  return r;
}

void ViewVote::add(const VkRect2D& rect, uint32_t draws) {
  if (!rect.extent.width || !rect.extent.height || !draws) return;
  auto same = [&](const VkRect2D& a) {
    return a.offset.x == rect.offset.x && a.offset.y == rect.offset.y && a.extent.width == rect.extent.width &&
           a.extent.height == rect.extent.height;
  };
  int weakest = 0;
  for (int i = 0; i < 3; ++i) {
    if (n[i] && same(r[i])) {
      n[i] += draws;
      return;
    }
    if (n[i] < n[weakest]) weakest = i;
  }
  if (n[weakest] > draws) return;  // keep the established ones
  r[weakest] = rect;
  n[weakest] = draws;
}

bool ViewVote::best(VkRect2D& out) const {
  int b = -1;
  for (int i = 0; i < 3; ++i)
    if (n[i] && (b < 0 || n[i] > n[b])) b = i;
  if (b < 0) return false;
  out = r[b];
  return true;
}

bool depthFlipY(int mode, bool zink, uint32_t vpPosDraws, uint32_t vpNegDraws) {
  if (mode == 0) return false;
  if (mode == 1) return true;
  return zink && vpPosDraws > vpNegDraws;
}

bool isZinkEngine(const char* engineName) {
  return engineName && std::strncmp(engineName, "mesa zink", 9) == 0;
}

VkRect2D resolveArea(const VkRect2D& renderArea, bool haveView, const VkRect2D& view, VkExtent2D image) {
  auto inside = [&](const VkRect2D& a) {
    return a.extent.width && a.extent.height && a.offset.x >= 0 && a.offset.y >= 0 &&
           uint64_t(a.offset.x) + a.extent.width <= image.width && uint64_t(a.offset.y) + a.extent.height <= image.height;
  };
  const bool ra = inside(renderArea);
  if (haveView && inside(view)) {
    const uint64_t va = uint64_t(view.extent.width) * view.extent.height;
    const uint64_t ref = ra ? uint64_t(renderArea.extent.width) * renderArea.extent.height
                            : uint64_t(image.width) * image.height;
    if (va * 4 >= ref) return view;
  }
  if (ra) return renderArea;
  return VkRect2D{{0, 0}, image};
}

// ---- pre-UI colour grab ------------------------------------------------------------

namespace {
VkFormat unormTwin(VkFormat f) {
  switch (f) {
    case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    default: return f;
  }
}
}  // namespace

bool preUiCompatible(VkFormat image, VkFormat swapchain) {
  if (image == VK_FORMAT_UNDEFINED || isDepthFormat(image)) return false;
  return unormTwin(image) == unormTwin(swapchain) || preUiNeedsBlit(image, swapchain);
}

bool preUiNeedsBlit(VkFormat image, VkFormat swapchain) {
  const bool ten = image == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || image == VK_FORMAT_A2R10G10B10_UNORM_PACK32;
  const VkFormat sw = unormTwin(swapchain);
  return ten && (sw == VK_FORMAT_B8G8R8A8_UNORM || sw == VK_FORMAT_R8G8B8A8_UNORM);
}

PreDraw classifyPreDraw(bool inPass, bool onMain, int depthTest, bool hasDepth, bool candidate) {
  if (!inPass) return PreDraw::Other;
  const bool test = hasDepth && depthTest != 0;
  if (onMain && test) return PreDraw::Scene;
  return candidate ? PreDraw::Candidate : PreDraw::Other;
}

void PreUiTracker::feed(int k, double f) {
  miss_ = 0;
  if (k != k_) return;  // result of an older boundary
  if (f <= goodMax_) {
    bad_ = 0;
    if (++good_ >= kGoodToLock) locked_ = true;
    return;
  }
  // ambiguous (between kGoodMax and kBadMin): a bad vote too (a lock taken on a
  // trivial frame, e.g. loading, must not stick when later frames do not match)
  good_ = 0;
  ++bad_;
  if (locked_) {
    if (bad_ >= kBadToUnlock) {
      locked_ = false;
      bad_ = 0;
    }
    return;
  }
  if (bad_ >= kBadToNext) {
    bad_ = 0;
    if (++k_ > maxK_) {
      k_ = minK_;
      cooldown_ = kCooldown;
      ++searches_;
    }
  }
}

void PreUiTracker::miss() {
  if (cooldown_ > 0) {
    --cooldown_;
    return;
  }
  ++miss_;
  // searching: boundary k is never reached (fewer non-scene draws after the scene)
  // -> later ones are not either: give up for a while
  if (!locked_ && k_ > 0 && miss_ >= kMissToGiveUp) {
    k_ = minK_;
    bad_ = good_ = miss_ = 0;
    cooldown_ = kCooldown;
    ++searches_;
    return;
  }
  if (miss_ >= kMissToUnlock) {
    locked_ = false;
    good_ = 0;
    miss_ = 0;
  }
}

float preUiAlphaMin(const float f[3], const float s[3], float eps) {
  float a = 0.0f;
  for (int c = 0; c < 3; ++c) {
    const float d = f[c] - s[c];
    if (std::fabs(d) <= eps) continue;
    const float room = d > 0 ? 1.0f - s[c] : s[c];
    a = std::max(a, room > 1e-4f ? std::min(std::fabs(d) / room, 1.0f) : 1.0f);
  }
  return a;
}

}  // namespace refrakt::layer::inj
