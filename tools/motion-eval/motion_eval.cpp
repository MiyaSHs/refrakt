// SPDX-License-Identifier: MIT-0
// refrakt-motion-eval: offline, headless (no swapchain) replay of a PNG frame
// sequence through the "motion" provider exactly as the layer drives it, or
// through a ReShade .fx motion technique via refrakt_fx; dumps the motion
// (current -> previous, px, prev = p + mv(p)) and confidence per frame as .npy
// and the GPU time per frame as timing.json. See tools/motion-eval/README.md.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <refrakt/dispatch.h>
#include <refrakt/frame.h>
#include <refrakt/provider.h>
#include <refrakt/motion/motion_layer.h>

#ifdef REFRAKT_EVAL_HAVE_DEPTH
#include "vk_glue.h"  // providers/depth: depthQueryVkHost (the layer glue, implemented here)
#endif

#ifdef REFRAKT_EVAL_HAVE_FX
#include <refrakt/effect.h>
#include "effect_module.hpp"
#include "refrakt_fx/compiler.h"
#include "refrakt_fx/fx_effect.h"
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_PNG
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wsign-compare"
#endif
#include "stb_image.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace fs = std::filesystem;

namespace {

const uint32_t kReadbackSpv[] = {
#include "readback.comp.inc"
};

// ------------------------------------------------------------------ utils

[[noreturn]] void die(const char* fmt, const std::string& a = {}) {
  std::fprintf(stderr, "refrakt-motion-eval: ");
  std::fprintf(stderr, fmt, a.c_str());
  std::fprintf(stderr, "\n");
  std::exit(1);
}

#define VKCHECK(x)                                                              \
  do {                                                                          \
    VkResult r_ = (x);                                                          \
    if (r_ != VK_SUCCESS) die("%s", std::string(#x) + " failed: " + std::to_string(r_)); \
  } while (0)

uint16_t toHalf(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t e = int32_t((x >> 23) & 0xff) - 127 + 15;
  uint32_t m = x & 0x7fffffu;
  if (((x >> 23) & 0xff) == 0xff) return uint16_t(sign | 0x7c00u | (m ? 0x200u : 0u));
  if (e >= 31) return uint16_t(sign | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return uint16_t(sign);
    m |= 0x800000u;
    uint32_t shift = uint32_t(14 - e);
    uint32_t h = m >> shift;
    if ((m >> (shift - 1)) & 1u) ++h;  // round half up
    return uint16_t(sign | h);
  }
  uint32_t h = sign | (uint32_t(e) << 10) | (m >> 13);
  if (m & 0x1000u) ++h;  // round half up (may carry into the exponent: fine)
  return uint16_t(h);
}

bool writeNpyF16(const fs::path& p, const std::vector<size_t>& shape, const std::vector<uint16_t>& data) {
  std::string sh = "(";
  for (size_t i = 0; i < shape.size(); ++i) sh += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? ", " : "");
  sh += ")";
  std::string hdr = "{'descr': '<f2', 'fortran_order': False, 'shape': " + sh + ", }";
  size_t total = 10 + hdr.size() + 1;
  hdr.append((64 - total % 64) % 64, ' ');
  hdr += '\n';
  std::ofstream f(p, std::ios::binary);
  if (!f) return false;
  const char magic[] = "\x93NUMPY\x01\x00";
  f.write(magic, 8);
  uint16_t len = uint16_t(hdr.size());
  f.write(reinterpret_cast<const char*>(&len), 2);
  f.write(hdr.data(), std::streamsize(hdr.size()));
  f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size() * 2));
  return bool(f);
}

// Minimal .npy reader: little-endian <f2 / <f4, C order; returns floats + shape.
bool readNpy(const fs::path& p, std::vector<float>& out, std::vector<size_t>& shape) {
  std::ifstream f(p, std::ios::binary);
  char magic[8];
  if (!f.read(magic, 8) || std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
  uint32_t len = 0;
  if (magic[6] == 1) {
    uint16_t l;
    f.read(reinterpret_cast<char*>(&l), 2);
    len = l;
  } else {
    f.read(reinterpret_cast<char*>(&len), 4);
  }
  std::string hdr(len, ' ');
  f.read(hdr.data(), len);
  const bool f16 = hdr.find("'<f2'") != std::string::npos;
  if (!f16 && hdr.find("'<f4'") == std::string::npos) return false;
  if (hdr.find("'fortran_order': False") == std::string::npos) return false;
  size_t a = hdr.find('(', hdr.find("'shape'")), b = hdr.find(')', a);
  shape.clear();
  size_t n = 1;
  for (std::string t = hdr.substr(a + 1, b - a - 1); !t.empty();) {
    size_t c = t.find(',');
    std::string v = t.substr(0, c);
    if (v.find_first_of("0123456789") != std::string::npos) shape.push_back(std::stoul(v)), n *= shape.back();
    if (c == std::string::npos) break;
    t = t.substr(c + 1);
  }
  out.resize(n);
  if (f16) {
    std::vector<uint16_t> h(n);
    f.read(reinterpret_cast<char*>(h.data()), std::streamsize(n * 2));
    for (size_t i = 0; i < n; ++i) {
      const uint32_t sign = uint32_t(h[i] & 0x8000u) << 16, e = (h[i] >> 10) & 0x1f, m = h[i] & 0x3ffu;
      float v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? INFINITY : std::ldexp(float(m | 0x400u), int(e) - 25);
      uint32_t bits;
      std::memcpy(&bits, &v, 4);
      bits |= sign;
      std::memcpy(&out[i], &bits, 4);
    }
  } else {
    f.read(reinterpret_cast<char*>(out.data()), std::streamsize(n * 4));
  }
  return bool(f);
}

std::optional<std::string> jsonField(const std::string& line, const std::string& key) {
  const std::string k = "\"" + key + "\"";
  size_t p = line.find(k);
  if (p == std::string::npos) return std::nullopt;
  p = line.find(':', p + k.size());
  if (p == std::string::npos) return std::nullopt;
  ++p;
  while (p < line.size() && line[p] == ' ') ++p;
  if (p >= line.size()) return std::nullopt;
  if (line[p] == '"') {
    size_t e = line.find('"', p + 1);
    return line.substr(p + 1, e - p - 1);
  }
  size_t e = line.find_first_of(",}", p);
  std::string v = line.substr(p, e - p);
  while (!v.empty() && v.back() == ' ') v.pop_back();
  if (v == "null") return std::nullopt;
  return v;
}

double percentile(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  double pos = q * double(v.size() - 1);
  size_t i = size_t(pos);
  double f = pos - double(i);
  return i + 1 < v.size() ? v[i] * (1 - f) + v[i + 1] * f : v[i];
}

// ------------------------------------------------------------------ args

struct Args {
  std::string list, dataset, clip, out;
  uint32_t resW = 0, resH = 0;
  std::string backend;  // nvof|compute|auto ("" = leave env)
  std::vector<std::pair<std::string, std::string>> env;
  std::string fx;       // file:technique:flowtex[:conftex]
  std::string fxRoot;
  std::string fxUnits = "uv";  // uv | px | texpx
  float fxSign = 1.0f;
  bool fxSwapDir = false;      // texture is prev->cur: negate (approximation)
  size_t maxFrames = 0, skip = 0, minFrames = 0;
  bool save = true, prime = true, validation = false, ofWait = false, split = true;
  int gpu = -1;
  bool depth = false;     // also run the "depth" provider (refraktd) and dump its output
  bool motionGt = false;  // motion = the dataset's <id>_flow.npy (engine-exact), no motion provider
  double fps = 60.0;      // FrameContext time base (the depth provider's rate control)
};

void usage() {
  std::puts(
      "usage: refrakt-motion-eval (--dataset DIR [--clip NAME] | --list FILE) --out DIR [options]\n"
      "  --res WxH            resample frames to WxH on the GPU (timing at 1080p/4K)\n"
      "  --backend B          nvof|compute|auto (sets REFRAKT_MOTION_BACKEND)\n"
      "  --env K=V            extra environment for the provider (repeatable), e.g.\n"
      "                       REFRAKT_MOTION_LUMA_DIV=4 REFRAKT_MOTION_NVOF_GRID=1\n"
      "  --fx FILE:TECH:FLOWTEX[:CONFTEX]  run a ReShade .fx technique instead of the provider\n"
      "  --fx-root DIR        shader root for includes (default ~/.local/share/refrakt/shaders)\n"
      "  --fx-units uv|px|texpx  unit of FLOWTEX (default uv: offset in UV, x W/H -> px)\n"
      "  --fx-sign S          multiply the converted vectors by S (default 1)\n"
      "  --max-frames N --skip N  limit the sequence (after ordering)\n"
      "  --min-frames N       replay the sequence until N frames (timing; the provider publishes\n"
      "                       its OF exec time every 120 samples: use >= 260)\n"
      "  --no-save            timing only    --no-prime  don't feed <id>_prev.png first\n"
      "  --sameframe 0|1      1 (default): two-part submit when the provider asks for it\n"
      "                       (same-frame NVOF); 0: one-frame-late; also sets REFRAKT_MOTION_SAMEFRAME\n"
      "  --no-split           never do the two-part (same-frame NVOF) submit, like a layer\n"
      "                       without motion::beginFrame(dev, true): NVOF one frame late\n"
      "  --of-wait            one-frame-late NVOF: also measure the OF queue wall time\n"
      "  --validation         enable VK_LAYER_KHRONOS_validation    --gpu N  device index\n"
      "  --depth              also run the depth provider (needs refraktd; REFRAKT_DEPTH_* env applies) and\n"
      "                       save <id>_depth.npy (R16F working res) + <id>_dunc.npy (depth.2 R) per frame\n"
      "  --motion-gt          motion = <id>_flow.npy of the dataset (engine-exact), reported as source 4\n"
      "  --fps F              frame rate of the replayed sequence (FrameContext time; default 60)");
}

Args parseArgs(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) die("missing value for %s", s);
      return argv[++i];
    };
    if (s == "--list") a.list = next();
    else if (s == "--dataset") a.dataset = next();
    else if (s == "--clip") a.clip = next();
    else if (s == "--out") a.out = next();
    else if (s == "--res") {
      std::string v = next();
      if (std::sscanf(v.c_str(), "%ux%u", &a.resW, &a.resH) != 2) die("bad --res %s", v);
    } else if (s == "--backend") a.backend = next();
    else if (s == "--env") {
      std::string v = next();
      size_t eq = v.find('=');
      if (eq == std::string::npos) die("bad --env %s", v);
      a.env.emplace_back(v.substr(0, eq), v.substr(eq + 1));
    } else if (s == "--fx") a.fx = next();
    else if (s == "--fx-root") a.fxRoot = next();
    else if (s == "--fx-units") a.fxUnits = next();
    else if (s == "--fx-sign") a.fxSign = std::stof(next());
    else if (s == "--max-frames") a.maxFrames = std::stoul(next());
    else if (s == "--skip") a.skip = std::stoul(next());
    else if (s == "--min-frames") a.minFrames = std::stoul(next());
    else if (s == "--no-save") a.save = false;
    else if (s == "--no-prime") a.prime = false;
    else if (s == "--of-wait") a.ofWait = true;
    else if (s == "--no-split") a.split = false;
    else if (s == "--sameframe") {
      // 0: beginFrame(dev, false) = one-frame-late NVOF; 1: two-part submit.
      std::string v = next();
      a.split = v != "0";
      a.env.emplace_back("REFRAKT_MOTION_SAMEFRAME", a.split ? "1" : "0");
    }
    else if (s == "--validation") a.validation = true;
    else if (s == "--depth") a.depth = true;
    else if (s == "--motion-gt") a.motionGt = true;
    else if (s == "--fps") a.fps = std::stod(next());
    else if (s == "--gpu") a.gpu = std::stoi(next());
    else if (s == "-h" || s == "--help") { usage(); std::exit(0); }
    else die("unknown option %s", s);
  }
  if ((a.list.empty() == a.dataset.empty()) || a.out.empty()) { usage(); std::exit(2); }
  return a;
}

// ------------------------------------------------------------------ frames

struct FrameIn {
  std::string id;     // output name
  fs::path png;
  bool save = true;   // false: priming frame (<id>_prev.png)
  std::string group;
  int64_t src = -1;
};

bool isAuxPng(const std::string& stem) {
  for (const char* suf : {"_prev", "_valid", "_occ", "_tsrc", "_mask", "_hud", "_flowvis"})
    if (stem.size() > std::strlen(suf) && stem.ends_with(suf)) return true;
  return stem == "hud";
}

int64_t trailingNumber(const std::string& s) {
  size_t e = s.size(), b = e;
  while (b > 0 && std::isdigit(static_cast<unsigned char>(s[b - 1]))) --b;
  return b == e ? -1 : std::stoll(s.substr(b));
}

std::vector<FrameIn> buildSequence(const Args& a) {
  struct Ent { std::string id, group; int64_t src; fs::path png; };
  std::vector<Ent> ents;
  fs::path dir;
  if (!a.list.empty()) {
    std::ifstream f(a.list);
    if (!f) die("cannot read %s", a.list);
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#') continue;
      fs::path p = line;
      if (p.is_relative()) p = fs::path(a.list).parent_path() / p;
      ents.push_back({p.stem().string(), "list", int64_t(ents.size()), p});
    }
  } else {
    dir = a.dataset;
    fs::path meta = dir / "meta.jsonl";
    if (fs::exists(meta)) {
      std::ifstream f(meta);
      std::string line;
      while (std::getline(f, line)) {
        auto id = jsonField(line, "id");
        if (!id) continue;
        // A clip number is only unique within its session (GMod: clip 1 of every map):
        // group by session + clip, or frames of different sessions with adjacent
        // src_frame numbers would be treated as consecutive (no prime, wrong pairs).
        const std::string sess = jsonField(line, "session").value_or("");
        const std::string clip = jsonField(line, "clip").value_or("");
        std::string group = sess.empty() ? clip : clip.empty() ? sess : sess + "/" + clip;
        if (!a.clip.empty() && group != a.clip && clip != a.clip && sess != a.clip) continue;
        auto src = jsonField(line, "src_frame");
        int64_t s = src ? std::stoll(*src) : trailingNumber(*id);
        fs::path png = dir / (*id + ".png");
        if (fs::exists(png)) ents.push_back({*id, group, s, png});
      }
    } else {
      for (auto& e : fs::directory_iterator(dir)) {
        if (e.path().extension() != ".png") continue;
        std::string stem = e.path().stem().string();
        if (isAuxPng(stem)) continue;
        if (!a.clip.empty() && stem.find(a.clip) == std::string::npos) continue;
        int64_t n = trailingNumber(stem);
        std::string group = n >= 0 ? stem.substr(0, stem.size() - std::to_string(n).size()) : stem;
        // keep zero padding out of the group: strip trailing digits
        while (!group.empty() && std::isdigit(static_cast<unsigned char>(group.back()))) group.pop_back();
        ents.push_back({stem, group, n, e.path()});
      }
    }
    std::stable_sort(ents.begin(), ents.end(), [](const Ent& x, const Ent& y) {
      return x.group != y.group ? x.group < y.group : x.src < y.src;
    });
  }
  if (a.skip) ents.erase(ents.begin(), ents.begin() + std::min(a.skip, ents.size()));
  if (a.maxFrames && ents.size() > a.maxFrames) ents.resize(a.maxFrames);

  std::vector<FrameIn> seq;
  for (size_t i = 0; i < ents.size(); ++i) {
    const Ent& e = ents[i];
    bool contiguous = i > 0 && ents[i - 1].group == e.group && ents[i - 1].src + 1 == e.src;
    if (!contiguous) {
      fs::path prev = e.png.parent_path() / (e.id + "_prev.png");
      if (a.prime && fs::exists(prev)) {
        seq.push_back({e.id + "_prev", prev, false, e.group, e.src - 1});
      } else if (i > 0) {
        std::fprintf(stderr, "refrakt-motion-eval: warning: discontinuity before %s (no _prev.png)\n",
                     e.id.c_str());
      }
    }
    seq.push_back({e.id, e.png, true, e.group, e.src});
  }
  return seq;
}

// ------------------------------------------------------------------ vulkan

struct Ctx {
  VkInstance inst = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t family = 0;
  uint32_t apiVersion = VK_API_VERSION_1_3;
  float tsPeriod = 1;
  VkPhysicalDeviceMemoryProperties mem{};
  bool nvofPatched = false;
};

uint32_t memType(const Ctx& c, uint32_t bits, VkMemoryPropertyFlags want) {
  for (uint32_t i = 0; i < c.mem.memoryTypeCount; ++i)
    if ((bits & (1u << i)) && (c.mem.memoryTypes[i].propertyFlags & want) == want) return i;
  die("no memory type");
}

struct Buf {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  void* map = nullptr;
  VkDeviceSize size = 0;
};

Buf makeBuf(const Ctx& c, VkDeviceSize size, VkBufferUsageFlags usage) {
  Buf b;
  b.size = size;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = size;
  bi.usage = usage;
  VKCHECK(vkCreateBuffer(c.dev, &bi, nullptr, &b.buf));
  VkMemoryRequirements r;
  vkGetBufferMemoryRequirements(c.dev, b.buf, &r);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = r.size;
  ai.memoryTypeIndex = memType(c, r.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  VKCHECK(vkAllocateMemory(c.dev, &ai, nullptr, &b.mem));
  VKCHECK(vkBindBufferMemory(c.dev, b.buf, b.mem, 0));
  VKCHECK(vkMapMemory(c.dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));
  return b;
}

void freeBuf(const Ctx& c, Buf& b) {
  if (b.buf) vkDestroyBuffer(c.dev, b.buf, nullptr);
  if (b.mem) vkFreeMemory(c.dev, b.mem, nullptr);
  b = {};
}

struct Image {
  VkImage img = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkExtent2D ext{};
  VkFormat fmt = VK_FORMAT_UNDEFINED;
};

Image makeImage(const Ctx& c, VkFormat fmt, VkExtent2D ext, VkImageUsageFlags usage) {
  Image im;
  im.ext = ext;
  im.fmt = fmt;
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = fmt;
  ci.extent = {ext.width, ext.height, 1};
  ci.mipLevels = ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = usage;
  VKCHECK(vkCreateImage(c.dev, &ci, nullptr, &im.img));
  VkMemoryRequirements r;
  vkGetImageMemoryRequirements(c.dev, im.img, &r);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = r.size;
  ai.memoryTypeIndex = memType(c, r.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  VKCHECK(vkAllocateMemory(c.dev, &ai, nullptr, &im.mem));
  VKCHECK(vkBindImageMemory(c.dev, im.img, im.mem, 0));
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = im.img;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = fmt;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  VKCHECK(vkCreateImageView(c.dev, &vi, nullptr, &im.view));
  return im;
}

void freeImage(const Ctx& c, Image& im) {
  if (im.view) vkDestroyImageView(c.dev, im.view, nullptr);
  if (im.img) vkDestroyImage(c.dev, im.img, nullptr);
  if (im.mem) vkFreeMemory(c.dev, im.mem, nullptr);
  im = {};
}

void imageBarrier(VkCommandBuffer cmd, VkImage img, VkImageLayout from, VkImageLayout to,
                  VkAccessFlags srcA, VkAccessFlags dstA, VkPipelineStageFlags srcS,
                  VkPipelineStageFlags dstS) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcAccessMask = srcA;
  b.dstAccessMask = dstA;
  b.oldLayout = from;
  b.newLayout = to;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = img;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  vkCmdPipelineBarrier(cmd, srcS, dstS, 0, 0, nullptr, 0, nullptr, 1, &b);
}

void memoryBarrier(VkCommandBuffer cmd) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                       1, &mb, 0, nullptr, 0, nullptr);
}

Ctx createDevice(const Args& a, refrakt::motion::DeviceCreatePatch& patch, bool wantNvof) {
  Ctx c;
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "refrakt-motion-eval";
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  const char* val = "VK_LAYER_KHRONOS_validation";
  if (a.validation) {
    ici.enabledLayerCount = 1;
    ici.ppEnabledLayerNames = &val;
  }
  VKCHECK(vkCreateInstance(&ici, nullptr, &c.inst));
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(c.inst, &n, nullptr);
  std::vector<VkPhysicalDevice> devs(n);
  vkEnumeratePhysicalDevices(c.inst, &n, devs.data());
  if (devs.empty()) die("no Vulkan device");
  if (a.gpu >= 0) {
    if (size_t(a.gpu) >= devs.size()) die("--gpu out of range");
    c.phys = devs[size_t(a.gpu)];
  } else {
    c.phys = devs[0];
    for (auto d : devs) {
      VkPhysicalDeviceProperties p;
      vkGetPhysicalDeviceProperties(d, &p);
      if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { c.phys = d; break; }
    }
  }
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(c.phys, &props);
  c.tsPeriod = props.limits.timestampPeriod;
  c.apiVersion = std::min<uint32_t>(props.apiVersion, VK_API_VERSION_1_3);
  vkGetPhysicalDeviceMemoryProperties(c.phys, &c.mem);
  std::fprintf(stderr, "refrakt-motion-eval: GPU %s\n", props.deviceName);

  vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &n, nullptr);
  std::vector<VkQueueFamilyProperties> fams(n);
  vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &n, fams.data());
  c.family = UINT32_MAX;
  for (uint32_t i = 0; i < n; ++i)
    if ((fams[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (fams[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
      c.family = i;
      break;
    }
  if (c.family == UINT32_MAX) die("no graphics+compute queue");
  if (!fams[c.family].timestampValidBits) std::fprintf(stderr, "refrakt-motion-eval: no timestamps\n");

  // What the app (vkcube-like) would pass; the motion patch adds NVOF on top,
  // as in the layer's vkCreateDevice.
  float prio = 1.0f;
  VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  q.queueFamilyIndex = c.family;
  q.queueCount = 1;
  q.pQueuePriorities = &prio;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &q;
  const VkDeviceCreateInfo* ci = patch.apply(c.inst, vkGetInstanceProcAddr, c.phys, dci, wantNvof);
  VkResult r = vkCreateDevice(c.phys, ci, nullptr, &c.dev);
  if (r != VK_SUCCESS && patch.modified()) {
    patch.markFallback();
    r = vkCreateDevice(c.phys, &dci, nullptr, &c.dev);
  }
  VKCHECK(r);
  c.nvofPatched = patch.opticalFlowEnabled();
  refrakt::motion::onDeviceCreated(c.dev, c.phys, c.inst, vkGetInstanceProcAddr, vkGetDeviceProcAddr,
                                   nullptr, &patch);
  vkGetDeviceQueue(c.dev, c.family, 0, &c.queue);
  return c;
}

#ifdef REFRAKT_EVAL_HAVE_DEPTH
refrakt::depth::VkHost g_depthHost;
bool g_depthHostSet = false;
void setDepthHost(const Ctx& c) {
  g_depthHost.getDeviceProcAddr = vkGetDeviceProcAddr;
  g_depthHost.memProps = c.mem;
  VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
  VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
  vkGetPhysicalDeviceProperties2(c.phys, &p2);
  std::memcpy(g_depthHost.deviceUUID, id.deviceUUID, 16);
  g_depthHost.vendorID = p2.properties.vendorID;
  g_depthHost.externalMemoryFd = false;  // not enabled here: shm transport
  g_depthHostSet = true;
}
#endif

// Compute pass that copies a sampled image into a float buffer.
struct Readback {
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipe = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkSampler sampler = VK_NULL_HANDLE;

  void init(const Ctx& c) {
    VkDescriptorSetLayoutBinding b[2] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.bindingCount = 2;
    dl.pBindings = b;
    VKCHECK(vkCreateDescriptorSetLayout(c.dev, &dl, nullptr, &dsl));
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &dsl;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &pr;
    VKCHECK(vkCreatePipelineLayout(c.dev, &pl, nullptr, &layout));
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm.codeSize = sizeof(kReadbackSpv);
    sm.pCode = kReadbackSpv;
    VkShaderModule mod;
    VKCHECK(vkCreateShaderModule(c.dev, &sm, nullptr, &mod));
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = mod;
    cp.stage.pName = "main";
    cp.layout = layout;
    VKCHECK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cp, nullptr, &pipe));
    vkDestroyShaderModule(c.dev, mod, nullptr);
    VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16},
                                  {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16}};
    VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dp.maxSets = 16;
    dp.poolSizeCount = 2;
    dp.pPoolSizes = ps;
    VKCHECK(vkCreateDescriptorPool(c.dev, &dp, nullptr, &pool));
    VkSamplerCreateInfo sc{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sc.magFilter = sc.minFilter = VK_FILTER_NEAREST;
    sc.addressModeU = sc.addressModeV = sc.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VKCHECK(vkCreateSampler(c.dev, &sc, nullptr, &sampler));
  }
  void destroy(const Ctx& c) {
    vkDestroySampler(c.dev, sampler, nullptr);
    vkDestroyDescriptorPool(c.dev, pool, nullptr);
    vkDestroyPipeline(c.dev, pipe, nullptr);
    vkDestroyPipelineLayout(c.dev, layout, nullptr);
    vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
  }
  void beginFrame(const Ctx& c) { vkResetDescriptorPool(c.dev, pool, 0); }
  // `view`'s image must be in `layout` (GENERAL for every refrakt image).
  void record(const Ctx& c, VkCommandBuffer cmd, VkImageView view, VkImageLayout il, VkExtent2D ext,
              int ch, const Buf& out) {
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl;
    VkDescriptorSet set;
    VKCHECK(vkAllocateDescriptorSets(c.dev, &ai, &set));
    VkDescriptorImageInfo ii{sampler, view, il};
    VkDescriptorBufferInfo bi{out.buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    w[0].dstSet = set;
    w[0].dstBinding = 0;
    w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[0].pImageInfo = &ii;
    w[1].dstSet = set;
    w[1].dstBinding = 1;
    w[1].descriptorCount = 1;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[1].pBufferInfo = &bi;
    vkUpdateDescriptorSets(c.dev, 2, w, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    int32_t pc[4] = {int32_t(ext.width), int32_t(ext.height), ch, 0};
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
    vkCmdDispatch(cmd, (ext.width + 7) / 8, (ext.height + 7) / 8, 1);
  }
};

// ------------------------------------------------------------------ FX texture capture
#ifdef REFRAKT_EVAL_HAVE_FX
// refrakt_fx creates its textures through the vkGetDeviceProcAddr we hand it
// (fx::setDeviceProcAddr); recording vkCreateImage lets us find a named
// texture without touching the fx runtime.
struct Created { VkImage img; VkFormat fmt; VkExtent3D ext; uint32_t levels; };
std::vector<Created> g_created;
PFN_vkCreateImage g_realCreateImage = nullptr;

VKAPI_ATTR VkResult VKAPI_CALL hookCreateImage(VkDevice d, const VkImageCreateInfo* ci,
                                               const VkAllocationCallbacks* a, VkImage* out) {
  VkResult r = g_realCreateImage(d, ci, a, out);
  if (r == VK_SUCCESS) g_created.push_back({*out, ci->format, ci->extent, ci->mipLevels});
  return r;
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hookGdpa(VkDevice d, const char* name) {
  if (!std::strcmp(name, "vkCreateImage")) {
    g_realCreateImage = reinterpret_cast<PFN_vkCreateImage>(vkGetDeviceProcAddr(d, name));
    return reinterpret_cast<PFN_vkVoidFunction>(&hookCreateImage);
  }
  return vkGetDeviceProcAddr(d, name);
}

VkFormat fxFormat(reshadefx::effect::texture_format f) {
  using F = reshadefx::effect::texture_format;
  switch (f) {
    case F::r8: return VK_FORMAT_R8_UNORM;
    case F::r16f: return VK_FORMAT_R16_SFLOAT;
    case F::r32f: return VK_FORMAT_R32_SFLOAT;
    case F::rg8: return VK_FORMAT_R8G8_UNORM;
    case F::rg16f: return VK_FORMAT_R16G16_SFLOAT;
    case F::rg16: return VK_FORMAT_R16G16_UNORM;
    case F::rg32f: return VK_FORMAT_R32G32_SFLOAT;
    case F::rgba16f: return VK_FORMAT_R16G16B16A16_SFLOAT;
    case F::rgba32f: return VK_FORMAT_R32G32B32A32_SFLOAT;
    default: return VK_FORMAT_UNDEFINED;  // don't care
  }
}

struct FxTex { VkImage img = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE; VkFormat fmt{}; VkExtent2D ext{}; };

bool nameMatches(const reshadefx::effect::texture& t, const std::string& want) {
  return t.name == want || t.unique_name == want ||
         (t.name.size() > want.size() && t.name.ends_with("::" + want));
}

// Map texture names to the VkImages refrakt_fx created (in module order).
std::map<std::string, FxTex> findFxTextures(const Ctx& c, const fs::path& file, const fs::path& root,
                                            VkExtent2D ext, const std::vector<std::string>& names) {
  refrakt::fx::CompileOptions o;
  o.width = ext.width;
  o.height = ext.height;
  o.includePaths = refrakt::fx::includePathsFor(root);
  std::string err;
  auto comp = refrakt::fx::compileFile(file, o, &err);
  if (!comp) die("fx compile failed: %s", err);
  struct Want { std::string name; VkFormat fmt; uint32_t w, h, levels; };
  std::vector<Want> order;  // non-semantic textures, module order (= creation order)
  for (const auto& t : comp->module->textures) {
    if (t.semantic == "COLOR" || t.semantic == "DEPTH") continue;
    uint32_t w = std::max(1u, t.width), h = std::max(1u, t.height);
    uint32_t maxL = 1u + uint32_t(std::floor(std::log2(double(std::max(w, h)))));
    order.push_back({t.name, fxFormat(t.format), w, h, std::clamp<uint32_t>(t.levels, 1u, maxL)});
  }
  auto match = [&](const Created& cr, const Want& w) {
    return cr.ext.width == w.w && cr.ext.height == w.h && cr.levels == w.levels &&
           (w.fmt == VK_FORMAT_UNDEFINED || w.fmt == cr.fmt);
  };
  size_t K = order.size(), start = SIZE_MAX;
  for (size_t i = 0; K && i + K <= g_created.size(); ++i) {
    bool ok = true;
    for (size_t k = 0; k < K && ok; ++k) ok = match(g_created[i + k], order[k]);
    if (ok) start = i;  // keep the last run (newest build)
  }
  if (start == SIZE_MAX) {
    for (const auto& w : order)
      std::fprintf(stderr, "refrakt-motion-eval: fx wants %s %ux%u L%u fmt %d\n", w.name.c_str(), w.w, w.h, w.levels,
                   int(w.fmt));
    std::fprintf(stderr, "refrakt-motion-eval: %zu images created by the fx runtime\n", g_created.size());
    die("fx: could not map the effect's textures to created images%s");
  }
  std::map<std::string, FxTex> out;
  for (const auto& n : names) {
    size_t k = 0;
    for (; k < K; ++k) {
      const auto& t = *std::find_if(comp->module->textures.begin(), comp->module->textures.end(),
                                    [&](const auto& x) { return x.name == order[k].name; });
      if (nameMatches(t, n)) break;
    }
    if (k == K) die("fx: texture %s not found in the effect", n);
    const Created& cr = g_created[start + k];
    FxTex ft;
    ft.img = cr.img;
    ft.fmt = cr.fmt;
    ft.ext = {cr.ext.width, cr.ext.height};
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = cr.img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = cr.fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VKCHECK(vkCreateImageView(c.dev, &vi, nullptr, &ft.view));
    std::fprintf(stderr, "refrakt-motion-eval: fx texture %s -> %ux%u fmt %d\n", n.c_str(), ft.ext.width,
                 ft.ext.height, int(ft.fmt));
    out[n] = ft;
  }
  return out;
}
#endif

// Upsample a low-res 2-channel field (nearest, like a POINT sampler) to W x H.
std::vector<float> upsampleNearest(const float* src, uint32_t sw, uint32_t sh, int ch, uint32_t W, uint32_t H) {
  std::vector<float> o(size_t(W) * H * ch);
  for (uint32_t y = 0; y < H; ++y) {
    uint32_t sy = std::min(sh - 1, uint32_t((y + 0.5) * sh / H));
    for (uint32_t x = 0; x < W; ++x) {
      uint32_t sx = std::min(sw - 1, uint32_t((x + 0.5) * sw / W));
      for (int c = 0; c < ch; ++c) o[(size_t(y) * W + x) * ch + c] = src[(size_t(sy) * sw + sx) * ch + c];
    }
  }
  return o;
}

}  // namespace

// ------------------------------------------------------------------ main

int main(int argc, char** argv) {
  Args a = parseArgs(argc, argv);
  const bool fxMode = !a.fx.empty();
  if (!a.backend.empty()) setenv("REFRAKT_MOTION_BACKEND", a.backend.c_str(), 1);
  for (auto& [k, v] : a.env) setenv(k.c_str(), v.c_str(), 1);
  fs::create_directories(a.out);
  if (!std::getenv("REFRAKT_LOG_FILE")) setenv("REFRAKT_LOG_FILE", (fs::path(a.out) / "refrakt.log").c_str(), 1);
  if (!std::getenv("REFRAKT_LOG_STDERR")) setenv("REFRAKT_LOG_STDERR", "1", 1);

  std::vector<FrameIn> seq = buildSequence(a);
  if (seq.empty()) die("no frames%s");
  if (a.minFrames > seq.size()) {  // replay (the wrap is a cut; ids repeat, last write wins)
    const std::vector<FrameIn> once = seq;
    while (seq.size() < a.minFrames) seq.insert(seq.end(), once.begin(), once.end());
  }
  int w0, h0, n0;
  if (!stbi_info(seq[0].png.c_str(), &w0, &h0, &n0)) die("cannot read %s", seq[0].png.string());
  const VkExtent2D ext = a.resW ? VkExtent2D{a.resW, a.resH} : VkExtent2D{uint32_t(w0), uint32_t(h0)};
  std::fprintf(stderr, "refrakt-motion-eval: %zu frames (%zu primes), %ux%u\n", seq.size(),
               size_t(std::count_if(seq.begin(), seq.end(), [](auto& f) { return !f.save; })), ext.width,
               ext.height);

  // The layer applies the NVOF device patch only when nvof/auto can be chosen.
  const char* be = std::getenv("REFRAKT_MOTION_BACKEND");
  const bool wantNvof = !fxMode && !(be && std::string(be) == "compute");
  refrakt::motion::DeviceCreatePatch patch;
  Ctx c = createDevice(a, patch, wantNvof);

  refrakt::DeviceDispatch dispatch{};  // the provider loads its own table (onDeviceCreated)
  dispatch.GetPhysicalDeviceMemoryProperties = vkGetPhysicalDeviceMemoryProperties;
  refrakt::ProviderSet providers;  // empty: no scene_cut provider

  // Colour = the layer's RGBA16F working copy (DisplaySdr: sRGB-encoded 0..1).
  Image color = makeImage(c, VK_FORMAT_R16G16B16A16_SFLOAT, ext,
                          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
  Image src{};
  Buf upload{};
  Readback rb;
  rb.init(c);
  Buf mvBuf = makeBuf(c, VkDeviceSize(ext.width) * ext.height * 2 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
  Buf confBuf = makeBuf(c, VkDeviceSize(ext.width) * ext.height * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
  Buf depthBuf{}, duncBuf{}, gtUpload{};
  Image gtMotion{};
  if (a.depth) {
#ifndef REFRAKT_EVAL_HAVE_DEPTH
    die("built without the depth provider%s");
#else
    setDepthHost(c);
    depthBuf = makeBuf(c, VkDeviceSize(ext.width) * ext.height * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    duncBuf = makeBuf(c, VkDeviceSize(ext.width) * ext.height * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
#endif
  }
  if (a.motionGt) {
    gtMotion = makeImage(c, VK_FORMAT_R32G32_SFLOAT, ext,
                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    gtUpload = makeBuf(c, VkDeviceSize(ext.width) * ext.height * 8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
  }

  VkCommandPool cpool;
  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpi.queueFamilyIndex = c.family;
  VKCHECK(vkCreateCommandPool(c.dev, &cpi, nullptr, &cpool));
  // pre = upload + resample into the working image (the layer's copy-in),
  // preTail = timestamp after the provider's same-frame prologue, cmd = frame.
  VkCommandBuffer cmds[3];
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = cpool;
  cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 3;
  VKCHECK(vkAllocateCommandBuffers(c.dev, &cai, cmds));
  VkCommandBuffer pre = cmds[0], preTail = cmds[1], cmd = cmds[2];
  VkFence fence;
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VKCHECK(vkCreateFence(c.dev, &fci, nullptr, &fence));
  VkQueryPool qpool;
  VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qci.queryCount = 4;  // 0/1 around record(), 2/3 around the provider's pre part
  VKCHECK(vkCreateQueryPool(c.dev, &qci, nullptr, &qpool));

  auto makeCtx = [&](uint64_t frame) {
    refrakt::FrameContext ctx;
    ctx.device = c.dev;
    ctx.phys = c.phys;
    ctx.vk = &dispatch;
    ctx.cmd = cmd;
    ctx.queueFamily = c.family;
    ctx.frameIndex = frame;
    ctx.deltaSeconds = 1.0 / a.fps;
    ctx.timeSeconds = double(frame) / a.fps;
    ctx.color = {color.img, color.view, color.fmt, ext, VK_IMAGE_LAYOUT_GENERAL};
    ctx.providers = &providers;
    ctx.framesInFlight = 2;
    ctx.apiVersion = c.apiVersion;
    return ctx;
  };

  // Put the colour image in GENERAL once (init needs a valid image).
  {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VKCHECK(vkBeginCommandBuffer(cmd, &bi));
    imageBarrier(cmd, color.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                 VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    VKCHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VKCHECK(vkQueueSubmit(c.queue, 1, &si, fence));
    VKCHECK(vkWaitForFences(c.dev, 1, &fence, VK_TRUE, UINT64_MAX));
    VKCHECK(vkResetFences(c.dev, 1, &fence));
  }

  std::unique_ptr<refrakt::Provider> motion;
#ifdef REFRAKT_EVAL_HAVE_FX
  std::unique_ptr<refrakt::Effect> effect;
  std::map<std::string, FxTex> fxTex;
  std::string fxFlowName, fxConfName;
#endif
  std::string mode;
  if (fxMode) {
#ifdef REFRAKT_EVAL_HAVE_FX
    // FILE:TECH:FLOWTEX[:CONFTEX]; FILE may contain ':' -> split from the right.
    std::vector<std::string> parts;
    std::string s = a.fx;
    for (int k = 0; k < 3; ++k) {
      size_t p = s.rfind(':');
      if (p == std::string::npos) break;
      parts.insert(parts.begin(), s.substr(p + 1));
      s = s.substr(0, p);
    }
    parts.insert(parts.begin(), s);
    // Either FILE:TECH:FLOW or FILE:TECH:FLOW:CONF; decide by whether parts[1] names a file.
    if (parts.size() == 4 && fs::exists(parts[0] + ":" + parts[1])) {
      parts[0] += ":" + parts[1];
      parts.erase(parts.begin() + 1);
    }
    if (parts.size() < 3) die("bad --fx %s (FILE:TECHNIQUE:FLOWTEX[:CONFTEX])", a.fx);
    fs::path file = fs::absolute(parts[0]);
    std::string tech = parts[1];
    fxFlowName = parts[2];
    if (parts.size() > 3) fxConfName = parts[3];
    fs::path root = a.fxRoot.empty() ? refrakt::fx::defaultShaderRoot() : fs::absolute(a.fxRoot);
    std::string rel = fs::relative(file, root).generic_string();
    if (rel.starts_with("..")) die("--fx file must be below --fx-root%s");
    refrakt::fx::setDeviceProcAddr(hookGdpa);
    refrakt::fx::setPhysicalDeviceMemoryProperties(vkGetPhysicalDeviceMemoryProperties);
    std::string name = "fx:" + rel + ":" + tech;
    effect = refrakt::fx::createEffect(name, root);
    if (!effect) die("cannot create %s", name);
    refrakt::FrameContext ctx = makeCtx(0);
    if (!effect->init(ctx)) die("%s init failed (see refrakt.log)", name);
    // The fx runtime builds on a worker thread since the async build (2026-12-09):
    // its textures exist only once ready() is true (and compiling the same file
    // here while the worker compiles it raced). Wait like the chain does.
    {
      const auto t0 = std::chrono::steady_clock::now();
      while (!effect->ready()) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(600)) die("%s: build did not finish", name);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
    }
    std::vector<std::string> want{fxFlowName};
    if (!fxConfName.empty()) want.push_back(fxConfName);
    fxTex = findFxTextures(c, file, root, ext, want);
    mode = name;
#else
    die("built without refrakt_fx%s");
#endif
  } else if (a.motionGt) {
    mode = "motion-gt";
  } else {
    motion = refrakt::createProvider("motion");
    if (!motion) die("motion provider not registered%s");
    refrakt::FrameContext ctx = makeCtx(0);
    if (!motion->init(ctx)) die("motion provider init failed (see refrakt.log)%s");
    mode = "motion";
  }

  std::unique_ptr<refrakt::Provider> depth;
  if (a.depth) {
    depth = refrakt::createProvider("depth");
    if (!depth) die("depth provider not registered%s");
    refrakt::FrameContext ctx = makeCtx(0);
    if (!depth->init(ctx)) die("depth provider init failed (see refrakt.log)%s");
    mode += "+depth";
  }

  std::vector<double> gpuMs, ofMs, wallMs;
  VkSemaphore ofSem = VK_NULL_HANDLE;  // learnt from collectSubmitSync waits
  bool sawNvof = false, haveStatus = false;
  refrakt::motion::MotionStatus status;
  std::vector<double> ofExec, stall;
  size_t splitFrames = 0, sameFrameFrames = 0;
  std::ofstream frames(fs::path(a.out) / "frames.jsonl");
  uint64_t frameIndex = 0, recordCount = 0;

  for (const FrameIn& fr : seq) {
    int w, h, nc;
    stbi_uc* px = stbi_load(fr.png.c_str(), &w, &h, &nc, 4);
    if (!px) die("cannot decode %s", fr.png.string());
    VkDeviceSize bytes = VkDeviceSize(w) * h * 4;
    if (!upload.buf || upload.size < bytes) {
      freeBuf(c, upload);
      upload = makeBuf(c, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    }
    std::memcpy(upload.map, px, bytes);
    stbi_image_free(px);
    bool newSrc = !src.img || src.ext.width != uint32_t(w) || src.ext.height != uint32_t(h);
    if (newSrc) {
      vkDeviceWaitIdle(c.dev);
      freeImage(c, src);
      src = makeImage(c, VK_FORMAT_R8G8B8A8_UNORM, {uint32_t(w), uint32_t(h)},
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    }

    rb.beginFrame(c);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKCHECK(vkBeginCommandBuffer(pre, &bi));
    vkCmdResetQueryPool(pre, qpool, 0, 4);
    // Upload + (re)sample into the working image: what the layer's copy-in does.
    imageBarrier(pre, src.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bic.imageExtent = {uint32_t(w), uint32_t(h), 1};
    vkCmdCopyBufferToImage(pre, upload.buf, src.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
    imageBarrier(pre, src.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT);
    imageBarrier(pre, color.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkImageBlit blit{};
    blit.srcSubresource = blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1] = {w, h, 1};
    blit.dstOffsets[1] = {int32_t(ext.width), int32_t(ext.height), 1};
    vkCmdBlitImage(pre, src.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, color.img,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
    imageBarrier(pre, color.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);

    if (a.motionGt) {
      // engine-exact motion: <id>_flow.npy (current -> previous px) at the working resolution
      std::vector<float> fl;
      std::vector<size_t> shp;
      fs::path fp = fr.png.parent_path() / (fr.id + "_flow.npy");
      const bool ok = fr.save && readNpy(fp, fl, shp) && shp.size() == 3 && shp[0] == ext.height &&
                      shp[1] == ext.width && shp[2] == 2;
      if (fr.save && !ok) die("--motion-gt: %s missing or not HxWx2 at the working resolution", fp.string());
      if (ok) std::memcpy(gtUpload.map, fl.data(), fl.size() * 4);
      else std::memset(gtUpload.map, 0, size_t(ext.width) * ext.height * 8);
      imageBarrier(pre, gtMotion.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT);
      VkBufferImageCopy gc{};
      gc.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      gc.imageExtent = {ext.width, ext.height, 1};
      vkCmdCopyBufferToImage(pre, gtUpload.buf, gtMotion.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &gc);
      imageBarrier(pre, gtMotion.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }
    vkCmdWriteTimestamp(pre, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 2);
    VKCHECK(vkEndCommandBuffer(pre));
    VKCHECK(vkBeginCommandBuffer(preTail, &bi));
    vkCmdWriteTimestamp(preTail, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 3);
    VKCHECK(vkEndCommandBuffer(preTail));
    VKCHECK(vkBeginCommandBuffer(cmd, &bi));
    // Same-frame NVOF: the layer announces a two-part submit before recording.
    refrakt::motion::beginFrame(c.dev, a.split);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 0);
    refrakt::FrameContext ctx = makeCtx(frameIndex);
    if (motion) motion->record(ctx);
    if (depth) {
      // what ProviderSet does in the layer: motion is recorded first, depth reads it by name
      providers.clearImages();
      if (a.motionGt) {
        providers.setImage("motion", {gtMotion.img, gtMotion.view, gtMotion.fmt, ext, VK_IMAGE_LAYOUT_GENERAL});
      } else if (motion) {
        if (const refrakt::ImageRef* o = motion->output()) providers.setImage("motion", *o);
        if (const refrakt::ImageRef* o = motion->output2()) providers.setImage("motion.2", *o);
      }
      depth->record(ctx);
    }
#ifdef REFRAKT_EVAL_HAVE_FX
    if (effect) effect->record(ctx);
#endif
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
    ++recordCount;

    memoryBarrier(cmd);
    VkExtent2D mvExt = ext, confExt = ext;
    bool haveMv = false, haveConf = false;
    if (motion) {
      if (const refrakt::ImageRef* o = motion->output()) {
        rb.record(c, cmd, o->view, o->layout, o->extent, 2, mvBuf);
        mvExt = o->extent;
        haveMv = true;
      }
      if (const refrakt::ImageRef* o = motion->output2()) {
        rb.record(c, cmd, o->view, o->layout, o->extent, 1, confBuf);
        confExt = o->extent;
        haveConf = true;
      }
    }
#ifdef REFRAKT_EVAL_HAVE_FX
    if (effect) {
      const FxTex& t = fxTex[fxFlowName];
      rb.record(c, cmd, t.view, VK_IMAGE_LAYOUT_GENERAL, t.ext, 2, mvBuf);
      mvExt = t.ext;
      haveMv = true;
      if (!fxConfName.empty()) {
        const FxTex& u = fxTex[fxConfName];
        rb.record(c, cmd, u.view, VK_IMAGE_LAYOUT_GENERAL, u.ext, 1, confBuf);
        confExt = u.ext;
        haveConf = true;
      }
    }
#endif
    bool haveDepth = false, haveDunc = false;
    if (depth) {
      if (const refrakt::ImageRef* o = depth->output()) {
        rb.record(c, cmd, o->view, o->layout, o->extent, 1, depthBuf);
        haveDepth = true;
      }
      if (const refrakt::ImageRef* o = depth->output2()) {
        rb.record(c, cmd, o->view, o->layout, o->extent, 1, duncBuf);
        haveDunc = true;
      }
    }
    if (a.motionGt) haveMv = false;  // nothing estimated to save
    VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    hb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0,
                         nullptr, 0, nullptr);
    VKCHECK(vkEndCommandBuffer(cmd));

    // ---- frame submission, exactly the layer's protocol (motion_layer.h):
    // collectSubmitSync -> [split: pre submit -> afterPreSubmit] -> main submit
    // (timeline waits/signals) -> afterSubmit.
    refrakt::motion::SubmitSync ss;
    refrakt::motion::collectSubmitSync(c.dev, ss);
    const bool split = !ss.preCommandBuffers.empty();
    auto t0 = std::chrono::steady_clock::now();
    if (split) {
      std::vector<VkCommandBuffer> pc{pre};
      pc.insert(pc.end(), ss.preCommandBuffers.begin(), ss.preCommandBuffers.end());
      pc.push_back(preTail);
      VkTimelineSemaphoreSubmitInfo ptl{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
      ptl.waitSemaphoreValueCount = uint32_t(ss.preWaitValues.size());
      ptl.pWaitSemaphoreValues = ss.preWaitValues.data();
      ptl.signalSemaphoreValueCount = uint32_t(ss.preSignalValues.size());
      ptl.pSignalSemaphoreValues = ss.preSignalValues.data();
      VkSubmitInfo psi{VK_STRUCTURE_TYPE_SUBMIT_INFO};
      psi.pNext = &ptl;
      psi.waitSemaphoreCount = uint32_t(ss.preWaitSemaphores.size());
      psi.pWaitSemaphores = ss.preWaitSemaphores.data();
      psi.pWaitDstStageMask = ss.preWaitStages.data();
      psi.commandBufferCount = uint32_t(pc.size());
      psi.pCommandBuffers = pc.data();
      psi.signalSemaphoreCount = uint32_t(ss.preSignalSemaphores.size());
      psi.pSignalSemaphores = ss.preSignalSemaphores.data();
      VkResult pr = vkQueueSubmit(c.queue, 1, &psi, VK_NULL_HANDLE);
      refrakt::motion::afterPreSubmit(c.dev, pr == VK_SUCCESS, ss);
      VKCHECK(pr);
    } else if (!ss.waitSemaphores.empty()) {
      ofSem = ss.waitSemaphores[0];  // one-frame-late hand-off: the OF timeline
    }
    VkTimelineSemaphoreSubmitInfo tl{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    tl.waitSemaphoreValueCount = uint32_t(ss.waitValues.size());
    tl.pWaitSemaphoreValues = ss.waitValues.data();
    tl.signalSemaphoreValueCount = uint32_t(ss.signalValues.size());
    tl.pSignalSemaphoreValues = ss.signalValues.data();
    VkCommandBuffer mc[2] = {pre, cmd};  // single submit: copy-in + frame
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.pNext = &tl;
    si.waitSemaphoreCount = uint32_t(ss.waitSemaphores.size());
    si.pWaitSemaphores = ss.waitSemaphores.data();
    si.pWaitDstStageMask = ss.waitStages.data();
    si.commandBufferCount = split ? 1 : 2;
    si.pCommandBuffers = split ? &cmd : mc;
    si.signalSemaphoreCount = uint32_t(ss.signalSemaphores.size());
    si.pSignalSemaphores = ss.signalSemaphores.data();
    VkResult sr = vkQueueSubmit(c.queue, 1, &si, fence);
    refrakt::motion::afterSubmit(c.dev, sr == VK_SUCCESS);
    VKCHECK(sr);
    VKCHECK(vkWaitForFences(c.dev, 1, &fence, VK_TRUE, 10'000'000'000ull));
    auto t1 = std::chrono::steady_clock::now();
    VKCHECK(vkResetFences(c.dev, 1, &fence));
    double ofThis = -1;
    // Optional (--of-wait, one-frame-late mode only): wall time from the fence to
    // the OF timeline reaching this frame's serial (the job runs after the submit).
    if (a.ofWait && !split && ofSem && recordCount >= 2) {
      VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
      wi.semaphoreCount = 1;
      wi.pSemaphores = &ofSem;
      uint64_t v = recordCount;
      wi.pValues = &v;
      if (vkWaitSemaphores(c.dev, &wi, 500'000'000ull) == VK_SUCCESS)
        ofThis = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    }
    refrakt::motion::MotionStatus st;
    if (motion && refrakt::motion::queryStatus(c.dev, st)) {
      status = st;
      haveStatus = true;
      if (st.ofExecMs >= 0 && frameIndex >= 2) ofExec.push_back(st.ofExecMs);
      if (st.stallMs >= 0 && frameIndex >= 2) stall.push_back(st.stallMs);
      if (std::string(st.backend) == "nvof") sawNvof = true;
      sameFrameFrames += st.sameFrame ? 1 : 0;
    }
    if (split) ++splitFrames;
    uint64_t ts[4] = {0, 0, 0, 0};
    double gms = -1;
    if (vkGetQueryPoolResults(c.dev, qpool, 0, 2, 16, ts, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
      gms = double(ts[1] - ts[0]) * c.tsPeriod * 1e-6;
    // split: + the provider's prologue in the pre submit
    if (split && gms >= 0 &&
        vkGetQueryPoolResults(c.dev, qpool, 2, 2, 16, ts + 2, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
      gms += double(ts[3] - ts[2]) * c.tsPeriod * 1e-6;
    double wms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    // The first frames include lazy pipeline/resource creation: keep them out of the stats.
    if (frameIndex >= 2) {
      gpuMs.push_back(gms);
      wallMs.push_back(wms);
      if (ofThis >= 0) ofMs.push_back(ofThis);
    }

    if (fr.save && a.save && haveMv) {
      const float* mv = static_cast<const float*>(mvBuf.map);
      std::vector<float> conv;
      if (fxMode) {
        // FX textures: convert units to px at the working resolution, upsample (nearest).
        std::vector<float> v(mv, mv + size_t(mvExt.width) * mvExt.height * 2);
        float sx = 1, sy = 1;
        if (a.fxUnits == "uv") sx = float(ext.width), sy = float(ext.height);
        else if (a.fxUnits == "texpx") sx = float(ext.width) / mvExt.width, sy = float(ext.height) / mvExt.height;
        for (size_t i = 0; i < v.size(); i += 2) v[i] *= sx * a.fxSign, v[i + 1] *= sy * a.fxSign;
        conv = (mvExt.width == ext.width && mvExt.height == ext.height)
                   ? v : upsampleNearest(v.data(), mvExt.width, mvExt.height, 2, ext.width, ext.height);
        mv = conv.data();
        mvExt = ext;
      }
      std::vector<uint16_t> h16(size_t(mvExt.width) * mvExt.height * 2);
      for (size_t i = 0; i < h16.size(); ++i) h16[i] = toHalf(mv[i]);
      writeNpyF16(fs::path(a.out) / (fr.id + "_mv.npy"), {mvExt.height, mvExt.width, 2}, h16);
      if (haveConf) {
        const float* cf = static_cast<const float*>(confBuf.map);
        std::vector<float> cconv;
        if (confExt.width != ext.width || confExt.height != ext.height) {
          cconv = upsampleNearest(cf, confExt.width, confExt.height, 1, ext.width, ext.height);
          cf = cconv.data();
          confExt = ext;
        }
        std::vector<uint16_t> c16(size_t(confExt.width) * confExt.height);
        for (size_t i = 0; i < c16.size(); ++i) c16[i] = toHalf(cf[i]);
        writeNpyF16(fs::path(a.out) / (fr.id + "_conf.npy"), {confExt.height, confExt.width}, c16);
      }
    }
    if (fr.save && a.save && (haveDepth || haveDunc)) {
      auto save1 = [&](const Buf& b, const char* suffix) {
        const float* v = static_cast<const float*>(b.map);
        std::vector<uint16_t> h16(size_t(ext.width) * ext.height);
        for (size_t i = 0; i < h16.size(); ++i) h16[i] = toHalf(v[i]);
        writeNpyF16(fs::path(a.out) / (fr.id + suffix), {ext.height, ext.width}, h16);
      };
      if (haveDepth) save1(depthBuf, "_depth.npy");
      if (haveDunc) save1(duncBuf, "_dunc.npy");
    }
    frames << "{\"id\": \"" << fr.id << "\", \"index\": " << frameIndex << ", \"depth\": "
           << (haveDepth ? "true" : "false") << ", \"saved\": "
           << (fr.save && a.save && haveMv ? "true" : "false") << ", \"gpu_ms\": " << gms
           << ", \"of_ms\": " << ofThis << ", \"wall_ms\": " << wms << "}\n";
    ++frameIndex;
  }

  // timing.json
  auto stats = [](const std::vector<double>& v) {
    std::ostringstream o;
    o << "{\"n\": " << v.size() << ", \"median_ms\": " << percentile(v, 0.5) << ", \"p95_ms\": "
      << percentile(v, 0.95) << ", \"mean_ms\": "
      << (v.empty() ? 0.0 : [&] { double s = 0; for (double x : v) s += x; return s / double(v.size()); }())
      << "}";
    return o.str();
  };
  std::ofstream tj(fs::path(a.out) / "timing.json");
  tj << "{\n  \"mode\": \"" << mode << "\",\n  \"width\": " << ext.width << ",\n  \"height\": " << ext.height
     << ",\n  \"frames\": " << seq.size() << ",\n  \"nvof_device\": " << (c.nvofPatched ? "true" : "false")
     << ",\n  \"nvof_used\": " << (sawNvof ? "true" : "false") << ",\n  \"env\": {";
  bool first = true;
  for (const char* k : {"REFRAKT_MOTION_BACKEND", "REFRAKT_MOTION_LUMA_DIV", "REFRAKT_MOTION_NVOF_GRID",
                        "REFRAKT_MOTION_NVOF_PERF", "REFRAKT_MOTION_SAMEFRAME", "REFRAKT_MOTION_SMOOTH",
                        "REFRAKT_MOTION_TEXCONF", "REFRAKT_MOTION_NVOF_HINT", "REFRAKT_MOTION_NVOF_COST",
                        "REFRAKT_MOTION_CONF_OUT"}) {
    if (const char* v = std::getenv(k)) {
      tj << (first ? "" : ", ") << "\"" << k << "\": \"" << v << "\"";
      first = false;
    }
  }
  tj << "},\n  \"split_frames\": " << splitFrames << ",\n  \"same_frame_frames\": " << sameFrameFrames;
  if (haveStatus)
    tj << ",\n  \"status\": {\"backend\": \"" << status.backend << "\", \"luma_div\": " << status.lumaDiv
       << ", \"grid_px\": " << status.gridPx << ", \"perf\": \"" << status.perf << "\", \"hints\": "
       << status.hints << ", \"cost\": " << status.cost << ", \"same_frame\": " << status.sameFrame
       << ", \"smooth\": " << status.smooth << ", \"tex_conf\": " << status.texConf << "}";
  tj << ",\n  \"gpu_record\": " << stats(gpuMs) << ",\n  \"of_exec\": " << stats(ofExec)
     << ",\n  \"of_stall\": " << stats(stall) << ",\n  \"of_queue_wall\": " << stats(ofMs)
     << ",\n  \"submit_wall\": " << stats(wallMs) << "\n}\n";
  tj.close();
  std::printf("%s %ux%u: gpu median %.3f ms p95 %.3f ms; backend %s grid %u perf %s; OF exec median %.3f ms,"
              " stall %.3f ms; split %zu/%zu frames\n",
              mode.c_str(), ext.width, ext.height, percentile(gpuMs, 0.5), percentile(gpuMs, 0.95),
              haveStatus ? status.backend : (sawNvof ? "nvof" : "-"), status.gridPx, status.perf,
              percentile(ofExec, 0.5), percentile(stall, 0.5), splitFrames, seq.size());

  vkDeviceWaitIdle(c.dev);
#ifdef REFRAKT_EVAL_HAVE_FX
  for (auto& [n, t] : fxTex) vkDestroyImageView(c.dev, t.view, nullptr);
  effect.reset();
#endif
  depth.reset();
  motion.reset();
  freeBuf(c, depthBuf);
  freeBuf(c, duncBuf);
  freeBuf(c, gtUpload);
  freeImage(c, gtMotion);
  vkDestroyQueryPool(c.dev, qpool, nullptr);
  vkDestroyFence(c.dev, fence, nullptr);
  vkDestroyCommandPool(c.dev, cpool, nullptr);
  freeBuf(c, mvBuf);
  freeBuf(c, confBuf);
  freeBuf(c, upload);
  freeImage(c, src);
  freeImage(c, color);
  rb.destroy(c);
  refrakt::motion::onDeviceDestroyed(c.dev);
  vkDestroyDevice(c.dev, nullptr);
  vkDestroyInstance(c.inst, nullptr);
  return 0;
}

#ifdef REFRAKT_EVAL_HAVE_DEPTH
// The layer's glue for the depth provider (layer.cpp / gshook.cpp do the same).
namespace refrakt::depth {
bool depthQueryVkHost(const FrameContext&, VkHost& out) {
  if (!g_depthHostSet) return false;
  out = g_depthHost;
  return true;
}
}  // namespace refrakt::depth
#endif
