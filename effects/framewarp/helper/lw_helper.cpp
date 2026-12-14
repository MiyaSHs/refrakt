// SPDX-License-Identifier: MIT-0
// refrakt-lw-helper.exe: Reflex 2 Frame Warp (NGX feature 15, "latewarp") on the
// Vulkan path, run as a Windows program under Wine.
//
// Why a Windows program: the Linux NGX core (libnvidia-ngx.so) only loads
// NVIDIA-signed ELF snippets and the driver ships no latewarp one
// (Latewarp.Available=0, FeatureNotFound; refrakt-ngx-probe --feature lw).
// NVIDIA's Windows NGX core for Wine (/usr/lib/nvidia/wine/_nvngx.dll) has a
// Vulkan API and nvngx_latewarp.dll exports a Vulkan snippet surface, so a
// Wine process can run the warp on its own VkDevice. docs/framewarp.md
// "Vulkan route".
//
// Modes:
//   --selftest [--size WxH] [--yaw DEG] [--frames N] [--out DIR]
//       synthetic scene (checker floor + near box), warps by DEG of yaw,
//       writes in.ppm / out.ppm, prints GPU ms per evaluate.
//   --replay DIR [--yaw DEG] [--pitch DEG] [--frames N] [--out DIR]
//       real frame: DIR/meta.txt ("W H fovy_deg near far depth_inverted"),
//       DIR/hudless.rgba (W*H*4 bytes), DIR/depth.f32 (W*H floats, device depth),
//       optional DIR/ui.rgba (HUD colour + alpha) and DIR/final.rgba (backbuffer).
//       Writes warped.ppm (+ warped_hud.ppm with the HUD path) and timing.
// Common: --core PATH (default C:\windows\system32\_nvngx.dll, then the
//   Wine driver dir), --snippet-dir DIR (folder holding nvngx_latewarp.dll),
//   --appid N, --no-matrix-buffer.
//
// Built with mingw-w64 (build.sh); the NGX SDK headers come from the meson
// -Ddlss=enabled build dir and are never committed. Nothing NVIDIA is linked.
#define NOMINMAX
#define VK_NO_PROTOTYPES
#define VK_USE_PLATFORM_WIN32_KHR
#include <windows.h>
#include <vulkan/vulkan.h>

#include <nvsdk_ngx_vk.h>

#include "../include/lw_protocol.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// ---- Vulkan loader (vulkan-1.dll = winevulkan) ----------------------------
#define VKF(X)                                                                                     \
  X(vkCreateInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties)                \
  X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkGetPhysicalDeviceMemoryProperties)                \
  X(vkEnumerateDeviceExtensionProperties) X(vkCreateDevice) X(vkGetDeviceQueue)                     \
  X(vkCreateCommandPool) X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer)  \
  X(vkQueueSubmit) X(vkQueueWaitIdle) X(vkFreeCommandBuffers) X(vkCreateImage)                      \
  X(vkGetImageMemoryRequirements) X(vkAllocateMemory) X(vkBindImageMemory) X(vkCreateImageView)     \
  X(vkCreateBuffer) X(vkGetBufferMemoryRequirements) X(vkBindBufferMemory) X(vkMapMemory)           \
  X(vkUnmapMemory) X(vkCmdPipelineBarrier) X(vkCmdCopyBufferToImage) X(vkCmdCopyImageToBuffer)      \
  X(vkCreateQueryPool) X(vkCmdResetQueryPool) X(vkCmdWriteTimestamp) X(vkGetQueryPoolResults)       \
  X(vkDeviceWaitIdle) X(vkCmdClearColorImage) X(vkGetImageMemoryRequirements2) X(vkCreateSemaphore) X(vkSignalSemaphore)
#define DECL(n) PFN_##n n = nullptr;
VKF(DECL)
#undef DECL
PFN_vkGetInstanceProcAddr gipa = nullptr;
PFN_vkGetDeviceProcAddr gdpa = nullptr;

// ---- NGX core (Wine _nvngx.dll) --------------------------------------------
struct Core {
  HMODULE mod = nullptr;
  decltype(&NVSDK_NGX_VULKAN_RequiredExtensions) RequiredExtensions = nullptr;
  decltype(&NVSDK_NGX_VULKAN_Init) Init = nullptr;
  // The core's Init_Ext2 (snippet-branch signature in nvsdk_ngx_vk.h): the one the
  // driver core accepts (the public Init answers OutOfDate, as on Linux).
  NVSDK_NGX_Result(NVSDK_CONV* InitExt2)(unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice,
                                         PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, NVSDK_NGX_Version,
                                         const NVSDK_NGX_Parameter*) = nullptr;
  decltype(&NVSDK_NGX_VULKAN_GetCapabilityParameters) GetCapabilityParameters = nullptr;
  decltype(&NVSDK_NGX_VULKAN_AllocateParameters) AllocateParameters = nullptr;
  decltype(&NVSDK_NGX_VULKAN_CreateFeature1) CreateFeature1 = nullptr;
  decltype(&NVSDK_NGX_VULKAN_EvaluateFeature) EvaluateFeature = nullptr;
  decltype(&NVSDK_NGX_VULKAN_ReleaseFeature) ReleaseFeature = nullptr;
} ngx;

const char* resName(unsigned r) {
  switch (r) {
    case 0x1: return "Success";
    case 0xBAD00000: return "Fail";
    case 0xBAD00001: return "FeatureNotSupported";
    case 0xBAD00002: return "PlatformError";
    case 0xBAD00003: return "FeatureAlreadyExists";
    case 0xBAD00004: return "FeatureNotFound";
    case 0xBAD00005: return "InvalidParameter";
    case 0xBAD00006: return "ScratchBufferTooSmall";
    case 0xBAD00007: return "NotInitialized";
    case 0xBAD00008: return "UnsupportedInputFormat";
    case 0xBAD00009: return "RWFlagMissing";
    case 0xBAD0000A: return "MissingInput";
    case 0xBAD0000B: return "UnableToInitializeFeature";
    case 0xBAD0000C: return "OutOfDate";
    case 0xBAD0000D: return "OutOfGPUMemory";
    case 0xBAD0000E: return "UnsupportedFormat";
    case 0xBAD0000F: return "UnableToWriteToAppDataPath";
    case 0xBAD00010: return "UnsupportedParameter";
    case 0xBAD00011: return "Denied";
    case 0xBAD00012: return "NotImplemented";
    default: return "?";
  }
}
// Key/value NVSDK_NGX_Parameter for Init_Ext2. --trace-init prints every key the core asks for.
class InitParams final : public NVSDK_NGX_Parameter {
 public:
  void Set(const char* n, unsigned long long v) override { put(n, double(v), nullptr); }
  void Set(const char* n, float v) override { put(n, v, nullptr); }
  void Set(const char* n, double v) override { put(n, v, nullptr); }
  void Set(const char* n, unsigned int v) override { put(n, v, nullptr); }
  void Set(const char* n, int v) override { put(n, v, nullptr); }
  void Set(const char* n, ID3D11Resource* v) override { put(n, 0, v); }
  void Set(const char* n, ID3D12Resource* v) override { put(n, 0, v); }
  void Set(const char* n, void* v) override { put(n, 0, v); }
  NVSDK_NGX_Result Get(const char* n, unsigned long long* o) const override { return num(n, o); }
  NVSDK_NGX_Result Get(const char* n, float* o) const override { return num(n, o); }
  NVSDK_NGX_Result Get(const char* n, double* o) const override { return num(n, o); }
  NVSDK_NGX_Result Get(const char* n, unsigned int* o) const override { return num(n, o); }
  NVSDK_NGX_Result Get(const char* n, int* o) const override { return num(n, o); }
  NVSDK_NGX_Result Get(const char* n, ID3D11Resource** o) const override { return ptr(n, o); }
  NVSDK_NGX_Result Get(const char* n, ID3D12Resource** o) const override { return ptr(n, o); }
  NVSDK_NGX_Result Get(const char* n, void** o) const override { return ptr(n, o); }
  void Reset() override { kv_.clear(); }
  bool trace = false;

 private:
  struct V { std::string k; double d; void* p; };
  std::vector<V> kv_;
  void put(const char* n, double d, void* p) {
    for (auto& e : kv_) if (e.k == n) { e.d = d; e.p = p; return; }
    kv_.push_back({n, d, p});
  }
  const V* find(const char* n) const {
    for (auto& e : kv_) if (e.k == n) { if (trace) std::printf("[init param] %s (set)\n", n); return &e; }
    if (trace) std::printf("[init param] %s (unset)\n", n ? n : "?");
    return nullptr;
  }
  template <class T> NVSDK_NGX_Result num(const char* n, T* o) const {
    const V* v = find(n);
    if (!v) return NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    *o = static_cast<T>(v->d);
    return NVSDK_NGX_Result_Success;
  }
  template <class T> NVSDK_NGX_Result ptr(const char* n, T** o) const {
    const V* v = find(n);
    if (!v) return NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    *o = static_cast<T*>(v->p);
    return NVSDK_NGX_Result_Success;
  }
};

bool ok(NVSDK_NGX_Result r) { return (static_cast<unsigned>(r) & 0xFFF00000u) != 0xBAD00000u; }

// ---- small maths: row vectors, D3D/DLSS convention (clip = v * M) ----------
struct M4 { float m[16]; };
M4 mul(const M4& a, const M4& b) {
  M4 r{};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      float s = 0;
      for (int k = 0; k < 4; ++k) s += a.m[i * 4 + k] * b.m[k * 4 + j];
      r.m[i * 4 + j] = s;
    }
  return r;
}
M4 ident() { M4 r{}; r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1; return r; }
// Left-handed perspective (x right, y up, z forward), reversed Z when inv.
M4 persp(float fovyDeg, float aspect, float n, float f, bool inv) {
  M4 r{};
  float ys = 1.f / std::tan(fovyDeg * 3.14159265f / 360.f), xs = ys / aspect;
  if (inv) std::swap(n, f);
  float q = f / (f - n);
  r.m[0] = xs; r.m[5] = ys; r.m[10] = q; r.m[11] = 1; r.m[14] = -n * q;
  return r;
}
// World->view for a camera turned by yaw (about +y) and pitch (about +x).
M4 view(float yawDeg, float pitchDeg) {
  float y = yawDeg * 3.14159265f / 180.f, p = pitchDeg * 3.14159265f / 180.f;
  M4 ry = ident(), rx = ident();
  // camera rotation R; view = R^T (row vectors: v_view = v_world * R^T)
  ry.m[0] = std::cos(y); ry.m[2] = -std::sin(y); ry.m[8] = std::sin(y); ry.m[10] = std::cos(y);
  rx.m[5] = std::cos(p); rx.m[6] = std::sin(p); rx.m[9] = -std::sin(p); rx.m[10] = std::cos(p);
  return mul(ry, rx);
}
bool inv4(const M4& a, M4& out) {  // Gauss-Jordan
  double m[4][8];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 8; ++j) m[i][j] = j < 4 ? a.m[i * 4 + j] : (j - 4 == i);
  for (int c = 0; c < 4; ++c) {
    int p = c;
    for (int r = c + 1; r < 4; ++r) if (std::fabs(m[r][c]) > std::fabs(m[p][c])) p = r;
    if (std::fabs(m[p][c]) < 1e-12) return false;
    for (int j = 0; j < 8; ++j) std::swap(m[c][j], m[p][j]);
    double d = m[c][c];
    for (int j = 0; j < 8; ++j) m[c][j] /= d;
    for (int r = 0; r < 4; ++r)
      if (r != c) { double f = m[r][c]; for (int j = 0; j < 8; ++j) m[r][j] -= f * m[c][j]; }
  }
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) out.m[i * 4 + j] = float(m[i][j + 4]);
  return true;
}

// ---- Vulkan context --------------------------------------------------------
struct Ctx {
  VkInstance inst = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t family = 0;
  VkCommandPool pool = VK_NULL_HANDLE;
  VkPhysicalDeviceMemoryProperties mem{};
  float tsPeriod = 1;
} C;

uint32_t memType(uint32_t bits, VkMemoryPropertyFlags want) {
  for (uint32_t i = 0; i < C.mem.memoryTypeCount; ++i)
    if ((bits & (1u << i)) && (C.mem.memoryTypes[i].propertyFlags & want) == want) return i;
  return UINT32_MAX;
}

struct Img {
  VkImage image = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkFormat fmt{};
  uint32_t w = 0, h = 0;
  bool rw = false;
  NVSDK_NGX_Resource_VK res() const {
    NVSDK_NGX_Resource_VK r{};
    r.Type = NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW;
    r.Resource.ImageViewInfo.ImageView = view;
    r.Resource.ImageViewInfo.Image = image;
    r.Resource.ImageViewInfo.SubresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    r.Resource.ImageViewInfo.Format = fmt;
    r.Resource.ImageViewInfo.Width = w;
    r.Resource.ImageViewInfo.Height = h;
    r.ReadWrite = rw;
    return r;
  }
};

bool makeImage(Img& o, VkFormat fmt, uint32_t w, uint32_t h, bool storage) {
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = fmt;
  ci.extent = {w, h, 1};
  ci.mipLevels = ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
             (storage ? VK_IMAGE_USAGE_STORAGE_BIT : 0);
  if (vkCreateImage(C.dev, &ci, nullptr, &o.image) != VK_SUCCESS) return false;
  VkMemoryRequirements req;
  vkGetImageMemoryRequirements(C.dev, o.image, &req);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = req.size;
  ai.memoryTypeIndex = memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  VkDeviceMemory m;
  if (vkAllocateMemory(C.dev, &ai, nullptr, &m) != VK_SUCCESS) return false;
  vkBindImageMemory(C.dev, o.image, m, 0);
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = o.image;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = fmt;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (vkCreateImageView(C.dev, &vi, nullptr, &o.view) != VK_SUCCESS) return false;
  o.fmt = fmt; o.w = w; o.h = h; o.rw = storage;
  return true;
}

struct Buf {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  void* map = nullptr;
  VkDeviceSize size = 0;
};
bool makeBuf(Buf& b, VkDeviceSize size, VkBufferUsageFlags usage, bool host) {
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.size = size;
  bci.usage = usage;
  if (vkCreateBuffer(C.dev, &bci, nullptr, &b.buf) != VK_SUCCESS) return false;
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(C.dev, b.buf, &req);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = req.size;
  ai.memoryTypeIndex = memType(req.memoryTypeBits, host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                                         : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
  if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
    fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    ai.pNext = &fi;
  }
  if (vkAllocateMemory(C.dev, &ai, nullptr, &b.mem) != VK_SUCCESS) return false;
  vkBindBufferMemory(C.dev, b.buf, b.mem, 0);
  if (host) vkMapMemory(C.dev, b.mem, 0, size, 0, &b.map);
  b.size = size;
  return true;
}

VkCommandBuffer begin() {
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = C.pool;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  vkAllocateCommandBuffers(C.dev, &ai, &cmd);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &bi);
  return cmd;
}
bool submitWait(VkCommandBuffer cmd) {
  vkEndCommandBuffer(cmd);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd;
  VkResult r = vkQueueSubmit(C.queue, 1, &si, VK_NULL_HANDLE);
  if (r == VK_SUCCESS) r = vkQueueWaitIdle(C.queue);
  vkFreeCommandBuffers(C.dev, C.pool, 1, &cmd);
  if (r != VK_SUCCESS) std::printf("submit/wait failed: %d\n", r);
  return r == VK_SUCCESS;
}
void barrierAll(VkCommandBuffer cmd) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                       nullptr, 0, nullptr);
}
void toGeneral(VkCommandBuffer cmd, const Img& i) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = i.image;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                       nullptr, 1, &b);
}
void upload(const Img& i, const void* data, size_t bytes) {
  Buf s;
  makeBuf(s, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
  std::memcpy(s.map, data, bytes);
  VkCommandBuffer cmd = begin();
  toGeneral(cmd, i);
  VkBufferImageCopy reg{};
  reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  reg.imageExtent = {i.w, i.h, 1};
  vkCmdCopyBufferToImage(cmd, s.buf, i.image, VK_IMAGE_LAYOUT_GENERAL, 1, &reg);
  barrierAll(cmd);
  submitWait(cmd);
}
std::vector<uint8_t> download(const Img& i, size_t bpp) {
  size_t bytes = size_t(i.w) * i.h * bpp;
  Buf d;
  makeBuf(d, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
  VkCommandBuffer cmd = begin();
  barrierAll(cmd);
  VkBufferImageCopy reg{};
  reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  reg.imageExtent = {i.w, i.h, 1};
  vkCmdCopyImageToBuffer(cmd, i.image, VK_IMAGE_LAYOUT_GENERAL, d.buf, 1, &reg);
  submitWait(cmd);
  std::vector<uint8_t> out(bytes);
  std::memcpy(out.data(), d.map, bytes);
  return out;
}
void writePpm(const std::string& path, const std::vector<uint8_t>& rgba, uint32_t w, uint32_t h) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return;
  std::fprintf(f, "P6\n%u %u\n255\n", w, h);
  std::vector<uint8_t> row(size_t(w) * 3);
  for (uint32_t y = 0; y < h; ++y) {
    for (uint32_t x = 0; x < w; ++x)
      for (int c = 0; c < 3; ++c) row[x * 3 + c] = rgba[(size_t(y) * w + x) * 4 + c];
    std::fwrite(row.data(), 1, row.size(), f);
  }
  std::fclose(f);
}
bool readFile(const std::string& path, std::vector<uint8_t>& out) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  out.resize(size_t(n));
  bool good = std::fread(out.data(), 1, out.size(), f) == out.size();
  std::fclose(f);
  return good;
}

bool hasExt(const std::vector<VkExtensionProperties>& v, const char* n) {
  for (auto& e : v) if (!std::strcmp(n, e.extensionName)) return true;
  return false;
}

bool loadVulkan() {
  HMODULE vk = LoadLibraryA("vulkan-1.dll");
  if (!vk) return false;
  gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(vk, "vkGetInstanceProcAddr"));
  if (!gipa) return false;
  vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
  return vkCreateInstance != nullptr;
}
void loadInstanceFns() {
#define LD(n) n = reinterpret_cast<PFN_##n>(gipa(C.inst, #n));
  VKF(LD)
#undef LD
  gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(C.inst, "vkGetDeviceProcAddr"));
}

bool loadCore(const std::string& path) {
  std::vector<std::string> cands;
  if (!path.empty()) cands.push_back(path);
  cands.push_back("_nvngx.dll");
  cands.push_back("C:\\windows\\system32\\_nvngx.dll");
  cands.push_back("Z:\\usr\\lib\\nvidia\\wine\\_nvngx.dll");
  for (auto& c : cands) {
    ngx.mod = LoadLibraryA(c.c_str());
    if (ngx.mod) {
      std::printf("core: %s\n", c.c_str());
      break;
    }
  }
  if (!ngx.mod) return false;
#define S(f, n) ngx.f = reinterpret_cast<decltype(ngx.f)>(GetProcAddress(ngx.mod, n));
  S(RequiredExtensions, "NVSDK_NGX_VULKAN_RequiredExtensions")
  S(Init, "NVSDK_NGX_VULKAN_Init")
  S(InitExt2, "NVSDK_NGX_VULKAN_Init_Ext2")
  S(GetCapabilityParameters, "NVSDK_NGX_VULKAN_GetCapabilityParameters")
  S(AllocateParameters, "NVSDK_NGX_VULKAN_AllocateParameters")
  S(CreateFeature1, "NVSDK_NGX_VULKAN_CreateFeature1")
  S(EvaluateFeature, "NVSDK_NGX_VULKAN_EvaluateFeature")
  S(ReleaseFeature, "NVSDK_NGX_VULKAN_ReleaseFeature")
#undef S
  return ngx.Init && ngx.AllocateParameters && ngx.CreateFeature1 && ngx.EvaluateFeature;
}

void setSubrect(NVSDK_NGX_Parameter* p, const char* key, uint32_t w, uint32_t h) {
  char name[128];
  std::snprintf(name, sizeof name, "%s.Subrect.Base.X", key); p->Set(name, 0u);
  std::snprintf(name, sizeof name, "%s.Subrect.Base.Y", key); p->Set(name, 0u);
  std::snprintf(name, sizeof name, "%s.Subrect.Width", key); p->Set(name, w);
  std::snprintf(name, sizeof name, "%s.Subrect.Height", key); p->Set(name, h);
}

std::wstring widen(const std::string& s) { return std::wstring(s.begin(), s.end()); }

// Unix fd (inherited from the Linux side) -> Win32 handle winevulkan can import
// (ntdll's wine_server_fd_to_handle; Wine only).
HANDLE fdToHandle(int fd) {
  using Fn = NTSTATUS(CDECL*)(int, unsigned int, unsigned int, HANDLE*);
  auto fn = reinterpret_cast<Fn>(GetProcAddress(GetModuleHandleA("ntdll.dll"), "wine_server_fd_to_handle"));
  if (!fn) return nullptr;
  HANDLE h = nullptr;
  NTSTATUS st = fn(fd, GENERIC_ALL, 0, &h);
  if (st != 0) { std::printf("wine_server_fd_to_handle(%d) = 0x%lx\n", fd, long(st)); return nullptr; }
  return h;
}

// Win32 handle -> the Unix fd behind it, in this process (ntdll's wine_server_handle_to_fd).
// For winevulkan's exported memory/semaphores the handle names a server D3DKMT object
// that holds the host driver's opaque fd.
int handleToFd(HANDLE h) {
  using Fn = NTSTATUS(CDECL*)(HANDLE, unsigned int, int*, unsigned int*);
  auto fn = reinterpret_cast<Fn>(GetProcAddress(GetModuleHandleA("ntdll.dll"), "wine_server_handle_to_fd"));
  if (!fn) return -1;
  int fd = -1;
  NTSTATUS st = fn(h, GENERIC_ALL, &fd, nullptr);
  if (st != 0) { std::printf("wine_server_handle_to_fd(%p) = 0x%lx\n", h, long(st)); return -1; }
  return fd;
}

// The NT handle vkGetMemory/SemaphoreWin32HandleKHR returns names a "shared" wrapper
// (wine_server_handle_to_fd answers OBJECT_TYPE_MISMATCH). The D3DKMT object that holds
// the fd was created during vkAllocateMemory / vkCreateSemaphore, and winevulkan keeps a
// handle to it in this process's handle table. So: list the handles that resolve to an
// fd before the call, call, and the new one is it.
struct FdHandles {
  std::vector<int> fdOf;  // per handle slot: fd (dup) or -1
  void snap() {
    fdOf.assign(kSlots, -1);
    for (int i = 1; i < kSlots; ++i) {
      int fd = handleToFdQuiet(reinterpret_cast<HANDLE>(uintptr_t(i) * 4));
      fdOf[i] = fd;
    }
  }
  static constexpr int kSlots = 4096;
  static int handleToFdQuiet(HANDLE h, bool keep = false) {
    using Fn = NTSTATUS(CDECL*)(HANDLE, unsigned int, int*, unsigned int*);
    static auto fn = reinterpret_cast<Fn>(GetProcAddress(GetModuleHandleA("ntdll.dll"), "wine_server_handle_to_fd"));
    using Rel = void(CDECL*)(HANDLE, int);
    static auto rel = reinterpret_cast<Rel>(GetProcAddress(GetModuleHandleA("ntdll.dll"), "wine_server_release_fd"));
    int fd = -1;
    if (!fn || fn(h, GENERIC_ALL, &fd, nullptr) != 0) return -1;
    if (!keep && rel) rel(h, fd);
    return fd;
  }
  // fds behind handles that appeared between two snapshots
  static std::vector<int> fresh(const FdHandles& before, const FdHandles& after) {
    std::vector<int> out;
    for (int i = 1; i < kSlots; ++i)
      if (before.fdOf[i] < 0 && after.fdOf[i] >= 0)
        out.push_back(handleToFdQuiet(reinterpret_cast<HANDLE>(uintptr_t(i) * 4), true));
    return out;
  }
};

// Export direction: this (Wine) process allocates exportable memory and a timeline
// semaphore, prints the Unix fds behind them; the Linux parent takes them with
// pidfd_getfd (allowed: it is our ancestor) and imports them as OPAQUE_FD.
int exportTest(uint32_t w, uint32_t h) {
  auto getMemH = reinterpret_cast<PFN_vkGetMemoryWin32HandleKHR>(gdpa(C.dev, "vkGetMemoryWin32HandleKHR"));
  auto getSemH = reinterpret_cast<PFN_vkGetSemaphoreWin32HandleKHR>(gdpa(C.dev, "vkGetSemaphoreWin32HandleKHR"));
  if (!getMemH || !getSemH) { std::printf("export: win32 handle entry points missing\n"); return 20; }
  VkExternalMemoryImageCreateInfo emi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
  emi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.pNext = &emi;
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = VK_FORMAT_R8G8B8A8_UNORM;
  ci.extent = {w, h, 1};
  ci.mipLevels = ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
             VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  Img img;
  if (vkCreateImage(C.dev, &ci, nullptr, &img.image) != VK_SUCCESS) return 21;
  VkMemoryRequirements req;
  vkGetImageMemoryRequirements(C.dev, img.image, &req);
  VkExportMemoryWin32HandleInfoKHR ewin{VK_STRUCTURE_TYPE_EXPORT_MEMORY_WIN32_HANDLE_INFO_KHR};
  ewin.dwAccess = GENERIC_ALL;
  VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  ded.image = img.image;
  ded.pNext = &ewin;
  VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
  exp.pNext = &ded;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.pNext = &exp;
  ai.allocationSize = req.size;
  ai.memoryTypeIndex = memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  VkDeviceMemory mem;
  FdHandles h0, h1;
  h0.snap();
  VkResult vr = vkAllocateMemory(C.dev, &ai, nullptr, &mem);
  if (vr != VK_SUCCESS) { std::printf("export: allocate = %d\n", vr); return 22; }
  h1.snap();
  auto memFds = FdHandles::fresh(h0, h1);
  vkBindImageMemory(C.dev, img.image, mem, 0);
  img.w = w; img.h = h; img.fmt = ci.format;
  std::vector<uint8_t> px(size_t(w) * h * 4, 0);
  for (uint32_t y = 0; y < h; ++y)
    for (uint32_t x = 0; x < w; ++x) {
      uint8_t* q = &px[(size_t(y) * w + x) * 4];
      q[0] = uint8_t(x); q[1] = uint8_t(y); q[2] = 77; q[3] = 255;
    }
  upload(img, px.data(), px.size());
  VkMemoryGetWin32HandleInfoKHR gh{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
  gh.memory = mem;
  gh.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
  HANDLE mh = nullptr;
  vr = getMemH(C.dev, &gh, &mh);
  int mfd = memFds.size() == 1 ? memFds[0] : -1;
  std::printf("export: memory handle %p (vr %d); new fd-backed handles: %zu -> fd %d\n", mh, vr, memFds.size(), mfd);

  VkExportSemaphoreWin32HandleInfoKHR esw{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR};
  esw.dwAccess = GENERIC_ALL;
  VkExportSemaphoreCreateInfo esc{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
  esc.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
  esc.pNext = &esw;
  VkSemaphoreTypeCreateInfo stc{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  stc.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  stc.pNext = &esc;
  VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  sci.pNext = &stc;
  VkSemaphore sem;
  h0.snap();
  vr = vkCreateSemaphore(C.dev, &sci, nullptr, &sem);
  h1.snap();
  auto semFds = FdHandles::fresh(h0, h1);
  int sfd = semFds.size() == 1 ? semFds[0] : -1;
  std::printf("export: semaphore new fd-backed handles: %zu\n", semFds.size());
  if (vr == VK_SUCCESS) {
    VkSemaphoreSignalInfo ss{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
    ss.semaphore = sem;
    ss.value = 7;
    vkSignalSemaphore(C.dev, &ss);
    VkSemaphoreGetWin32HandleInfoKHR sgh{VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR};
    sgh.semaphore = sem;
    sgh.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    HANDLE sh = nullptr;
    getSemH(C.dev, &sgh, &sh);
  }
  std::printf("export: timeline semaphore (vr %d, value 7) -> fd %d\n", vr, sfd);
  std::printf("EXPORT img %d %llu %u %u sem %d pid-check\n", mfd, (unsigned long long)req.size, w, h, sfd);
  std::fflush(stdout);
  // Stay alive until the parent closes our stdin.
  char b[64];
  DWORD got = 0;
  while (ReadFile(GetStdHandle(STD_INPUT_HANDLE), b, sizeof b, &got, nullptr) && got) {}
  return 0;
}

// Import an RGBA8 image exported by the Linux side (VK_KHR_external_memory_fd,
// opaque fd) as OPAQUE_WIN32 and read it back: zero-copy feasibility.
int shareTest(int fd, VkDeviceSize size, uint32_t w, uint32_t h) {
  HANDLE hd = fdToHandle(fd);
  std::printf("share: fd %d -> handle %p\n", fd, hd);
  if (!hd) return 10;
  VkExternalMemoryImageCreateInfo emi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
  emi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.pNext = &emi;
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = VK_FORMAT_R8G8B8A8_UNORM;
  ci.extent = {w, h, 1};
  ci.mipLevels = ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
             VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  Img img;
  VkResult vr = vkCreateImage(C.dev, &ci, nullptr, &img.image);
  if (vr != VK_SUCCESS) { std::printf("share: vkCreateImage = %d\n", vr); return 11; }
  VkMemoryRequirements req;
  vkGetImageMemoryRequirements(C.dev, img.image, &req);
  VkImportMemoryWin32HandleInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR};
  imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
  imp.handle = hd;
  VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  ded.image = img.image;
  imp.pNext = &ded;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.pNext = &imp;
  ai.allocationSize = size ? size : req.size;
  ai.memoryTypeIndex = memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  VkDeviceMemory mem;
  vr = vkAllocateMemory(C.dev, &ai, nullptr, &mem);
  std::printf("share: import (size %llu, req %llu, type %u) = %d\n", (unsigned long long)ai.allocationSize,
              (unsigned long long)req.size, ai.memoryTypeIndex, vr);
  if (vr != VK_SUCCESS) return 12;
  vkBindImageMemory(C.dev, img.image, mem, 0);
  img.w = w; img.h = h; img.fmt = ci.format;
  auto px = download(img, 4);
  uint32_t pts[4][2] = {{0, 0}, {w / 2, h / 2}, {w - 1, 0}, {0, h - 1}};
  for (auto& q : pts) {
    const uint8_t* c = &px[(size_t(q[1]) * w + q[0]) * 4];
    std::printf("RESULT share pixel(%u,%u) = %u %u %u %u\n", q[0], q[1], c[0], c[1], c[2], c[3]);
  }
  return 0;
}

struct Frame {
  uint32_t w = 0, h = 0;
  float fovy = 70, nearZ = 1, farZ = 10000;
  bool depthInverted = true;
  std::vector<uint8_t> hudless;   // RGBA8
  std::vector<float> depth;       // device depth
  std::vector<uint8_t> ui;        // RGBA8 HUD colour + alpha (optional)
  std::vector<uint8_t> finalImg;  // RGBA8 backbuffer (optional)
};

void synth(Frame& f) {
  f.hudless.assign(size_t(f.w) * f.h * 4, 255);
  f.depth.assign(size_t(f.w) * f.h, 0.f);
  M4 proj = persp(f.fovy, float(f.w) / f.h, f.nearZ, f.farZ, f.depthInverted);
  for (uint32_t y = 0; y < f.h; ++y)
    for (uint32_t x = 0; x < f.w; ++x) {
      size_t i = size_t(y) * f.w + x;
      uint8_t* p = &f.hudless[i * 4];
      // ray through pixel
      float ndcX = (x + 0.5f) / f.w * 2 - 1, ndcY = 1 - (y + 0.5f) / f.h * 2;
      float vx = ndcX / proj.m[0], vy = ndcY / proj.m[5];  // view-space dir at z=1
      float z = 0;
      bool box = std::fabs(ndcX) < 0.25f && std::fabs(ndcY) < 0.35f;
      if (box) {
        z = 4.f;  // near box
        int c = ((int(std::floor(vx * z * 4)) + int(std::floor(vy * z * 4))) & 1);
        p[0] = c ? 230 : 180; p[1] = c ? 60 : 30; p[2] = 40;
      } else if (vy < -0.05f) {  // floor at y = -2
        z = std::min(-2.f / vy, 400.f);
        int c = ((int(std::floor(vx * z)) + int(std::floor(z))) & 1);
        p[0] = p[1] = p[2] = c ? 200 : 60;
      } else {  // far wall with vertical stripes
        z = 400.f;
        int c = int(std::floor(vx * 12)) & 1;
        p[0] = c ? 70 : 40; p[1] = c ? 110 : 80; p[2] = c ? 200 : 160;
      }
      // device depth = (z*m10 + m14) / z
      f.depth[i] = (z * proj.m[10] + proj.m[14]) / z;
    }
}

bool loadReplay(const std::string& dir, Frame& f) {
  std::vector<uint8_t> meta;
  if (!readFile(dir + "\\meta.txt", meta)) return false;
  meta.push_back(0);
  int inv = 1;
  if (std::sscanf(reinterpret_cast<char*>(meta.data()), "%u %u %f %f %f %d", &f.w, &f.h, &f.fovy, &f.nearZ,
                  &f.farZ, &inv) < 5)
    return false;
  f.depthInverted = inv != 0;
  std::vector<uint8_t> d;
  if (!readFile(dir + "\\hudless.rgba", f.hudless) || !readFile(dir + "\\depth.f32", d)) return false;
  if (f.hudless.size() != size_t(f.w) * f.h * 4 || d.size() != size_t(f.w) * f.h * 4) {
    std::printf("replay: size mismatch\n");
    return false;
  }
  f.depth.resize(size_t(f.w) * f.h);
  std::memcpy(f.depth.data(), d.data(), d.size());
  readFile(dir + "\\ui.rgba", f.ui);
  readFile(dir + "\\final.rgba", f.finalImg);
  if (!f.ui.empty() && f.ui.size() != f.hudless.size()) f.ui.clear();
  if (!f.finalImg.empty() && f.finalImg.size() != f.hudless.size()) f.finalImg.clear();
  return true;
}

// ---- --serve: the helper end of lw_protocol.h -------------------------------
struct Shared {
  Img img;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  int fd = -1;
  VkDeviceSize size = 0;
  uint32_t bits = 0;
};

bool exportImage(Shared& s, VkFormat fmt, uint32_t w, uint32_t h) {
  VkExternalMemoryImageCreateInfo emi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
  emi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.pNext = &emi;
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = fmt;
  ci.extent = {w, h, 1};
  ci.mipLevels = ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = refrakt::lw::kUsage;
  if (vkCreateImage(C.dev, &ci, nullptr, &s.img.image) != VK_SUCCESS) return false;
  VkMemoryRequirements req;
  vkGetImageMemoryRequirements(C.dev, s.img.image, &req);
  VkExportMemoryWin32HandleInfoKHR ewin{VK_STRUCTURE_TYPE_EXPORT_MEMORY_WIN32_HANDLE_INFO_KHR};
  ewin.dwAccess = GENERIC_ALL;
  VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  ded.image = s.img.image;
  ded.pNext = &ewin;
  VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
  exp.pNext = &ded;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.pNext = &exp;
  ai.allocationSize = req.size;
  ai.memoryTypeIndex = memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  FdHandles h0, h1;
  h0.snap();
  if (vkAllocateMemory(C.dev, &ai, nullptr, &s.mem) != VK_SUCCESS) return false;
  h1.snap();
  auto fds = FdHandles::fresh(h0, h1);
  if (fds.size() != 1) {
    std::printf("serve: %zu new fd-backed handles after an allocation (expected 1)\n", fds.size());
    return false;
  }
  s.fd = fds[0];
  vkBindImageMemory(C.dev, s.img.image, s.mem, 0);
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = s.img.image;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = fmt;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (vkCreateImageView(C.dev, &vi, nullptr, &s.img.view) != VK_SUCCESS) return false;
  s.img.fmt = fmt; s.img.w = w; s.img.h = h; s.img.rw = true;
  s.size = req.size;
  s.bits = req.memoryTypeBits;
  VkCommandBuffer cmd = begin();
  toGeneral(cmd, s.img);
  barrierAll(cmd);
  submitWait(cmd);
  return true;
}

HANDLE openPath(const std::string& p, DWORD access) {
  return CreateFileA(p.c_str(), access, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
}

int serve(const std::string& ctrlPath, const std::string& reqPath, const std::string& donePath, uint32_t W,
          uint32_t H, bool spin) {
  using namespace refrakt::lw;
  HANDLE cf = openPath(ctrlPath, GENERIC_READ | GENERIC_WRITE);
  if (cf == INVALID_HANDLE_VALUE) { std::printf("serve: cannot open %s\n", ctrlPath.c_str()); return 30; }
  HANDLE map = CreateFileMappingA(cf, nullptr, PAGE_READWRITE, 0, sizeof(LwControl), nullptr);
  auto* ctl = map ? static_cast<LwControl*>(MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(LwControl))) : nullptr;
  if (!ctl) { std::printf("serve: cannot map the control block\n"); return 31; }
  HANDLE req = openPath(reqPath, GENERIC_READ), done = openPath(donePath, GENERIC_WRITE);
  if (req == INVALID_HANDLE_VALUE || done == INVALID_HANDLE_VALUE) { std::printf("serve: cannot open the FIFOs\n"); return 32; }
  auto send = [&](LwMsg m) { DWORD n = 0; WriteFile(done, &m, sizeof m, &n, nullptr); };
  auto fail = [&](const char* why) {
    std::snprintf(ctl->status, sizeof ctl->status, "%s", why);
    ctl->ready = 2;
    send(LwMsg{kFailed, 0, 0, 0, 0});
    std::printf("serve: %s\n", why);
    return 33;
  };
  const bool hud = ctl->useHud != 0;
  Shared sh[kSlots];
  if (!exportImage(sh[kHudless], VK_FORMAT_R8G8B8A8_UNORM, W, H) || !exportImage(sh[kDepth], VK_FORMAT_R32_SFLOAT, W, H) ||
      !exportImage(sh[kOutput], VK_FORMAT_R8G8B8A8_UNORM, W, H) ||
      (hud && (!exportImage(sh[kUi], VK_FORMAT_R8G8B8A8_UNORM, W, H) ||
               !exportImage(sh[kBackbuffer], VK_FORMAT_R8G8B8A8_UNORM, W, H))))
    return fail("exporting the shared images failed");

  NVSDK_NGX_Parameter* p = nullptr;
  if (!ok(ngx.AllocateParameters(&p)) || !p) return fail("NGX AllocateParameters failed");
  p->Set(NVSDK_NGX_Parameter_CreationNodeMask, 1u);
  p->Set(NVSDK_NGX_Parameter_VisibilityNodeMask, 1u);
  p->Set("Latewarp.Output.Width", W);
  p->Set("Latewarp.Output.Height", H);
  NVSDK_NGX_Handle* feat = nullptr;
  VkCommandBuffer cmd = begin();
  NVSDK_NGX_Result r = ngx.CreateFeature1(C.dev, cmd, static_cast<NVSDK_NGX_Feature>(15), p, &feat);
  submitWait(cmd);
  if (!ok(r) || !feat) return fail("NGX latewarp create failed");

  Buf mbuf;
  makeBuf(mbuf, 128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, true);
  NVSDK_NGX_Resource_VK rMat{};
  rMat.Type = NVSDK_NGX_RESOURCE_VK_TYPE_VK_BUFFER;
  rMat.Resource.BufferInfo.Buffer = mbuf.buf;
  rMat.Resource.BufferInfo.SizeInBytes = 128;
  VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qpi.queryCount = 2;
  VkQueryPool qp;
  vkCreateQueryPool(C.dev, &qpi, nullptr, &qp);
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = C.pool;
  cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 1;
  VkCommandBuffer wcmd;
  vkAllocateCommandBuffers(C.dev, &cai, &wcmd);
  auto pfnCreateFence = reinterpret_cast<PFN_vkCreateFence>(gdpa(C.dev, "vkCreateFence"));
  auto pfnWait = reinterpret_cast<PFN_vkWaitForFences>(gdpa(C.dev, "vkWaitForFences"));
  auto pfnReset = reinterpret_cast<PFN_vkResetFences>(gdpa(C.dev, "vkResetFences"));
  auto pfnResetCmd = reinterpret_cast<PFN_vkResetCommandBuffer>(gdpa(C.dev, "vkResetCommandBuffer"));
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence;
  pfnCreateFence(C.dev, &fci, nullptr, &fence);

  for (int i = 0; i < int(kSlots); ++i) {
    ctl->fd[i] = sh[i].fd;
    ctl->size[i] = sh[i].size;
    ctl->format[i] = i == kDepth ? kFormatR32f : kFormatRgba8;
    ctl->memoryTypeBits[i] = sh[i].bits;
  }
  std::snprintf(ctl->status, sizeof ctl->status, "ready %ux%u", W, H);
  MemoryBarrier();
  ctl->ready = 1;
  send(LwMsg{kReady, 0, 0, 0, 0});
  std::printf("serve: ready %ux%u (fds %d %d %d %d %d)\n", W, H, sh[0].fd, sh[1].fd, sh[2].fd, sh[3].fd, sh[4].fd);

  NVSDK_NGX_Resource_VK rH = sh[kHudless].img.res(), rD = sh[kDepth].img.res(), rO = sh[kOutput].img.res();
  NVSDK_NGX_Resource_VK rU = sh[kUi].img.res(), rB = sh[kBackbuffer].img.res();
  LARGE_INTEGER freq;
  QueryPerformanceFrequency(&freq);
  for (;;) {
    LwMsg m{};
    DWORD n = 0;
    if (spin) {
      // (unused unless --spin: polls ctl->frameId instead of blocking on REQ)
      static uint64_t last = 0;
      while (*reinterpret_cast<volatile uint64_t*>(&ctl->frameId) == last) YieldProcessor();
      last = ctl->frameId;
      m.type = kWarp;
      m.frame = last;
    } else if (!ReadFile(req, &m, sizeof m, &n, nullptr) || n != sizeof m) {
      break;
    }
    if (m.type == kQuit) break;
    if (m.type != kWarp) continue;
    LARGE_INTEGER t0, t1;
    QueryPerformanceCounter(&t0);
    LwCamera cam = ctl->cam;  // latest cameras, written just before the request
    M4 tv, tp, rv, rp, vpT, vpR, ivpT{}, mm{}, im{};
    std::memcpy(tv.m, cam.worldToView, 64); std::memcpy(tp.m, cam.viewToClip, 64);
    std::memcpy(rv.m, cam.renderedWorldToView, 64); std::memcpy(rp.m, cam.renderedViewToClip, 64);
    vpT = mul(tv, tp); vpR = mul(rv, rp);
    inv4(vpT, ivpT);
    mm = mul(ivpT, vpR);
    inv4(mm, im);
    std::memcpy(mbuf.map, mm.m, 64);
    std::memcpy(static_cast<char*>(mbuf.map) + 64, im.m, 64);
    p->Set("Latewarp.HudlessColor", static_cast<void*>(&rH));
    p->Set("Depth", static_cast<void*>(&rD));
    p->Set("Output", static_cast<void*>(&rO));
    p->Set("MotionVectors", static_cast<void*>(nullptr));
    p->Set("Latewarp.NoWarpMask", static_cast<void*>(nullptr));
    p->Set("Latewarp.Backbuffer", hud ? static_cast<void*>(&rB) : nullptr);
    p->Set("Latewarp.UIColorAlpha", hud ? static_cast<void*>(&rU) : nullptr);
    setSubrect(p, "Latewarp.HudlessColor", W, H);
    setSubrect(p, "Latewarp.Depth", W, H);
    setSubrect(p, "Latewarp.Output", W, H);
    setSubrect(p, "Latewarp.Backbuffer", W, H);
    setSubrect(p, "Latewarp.UIColorAlpha", W, H);
    setSubrect(p, "Latewarp.NoWarpMask", 0, 0);
    p->Set("Latewarp.MatrixBuffer", static_cast<void*>(&rMat));
    p->Set("Latewarp.WorldToViewMatrix", static_cast<void*>(cam.worldToView));
    p->Set("Latewarp.ViewToClipMatrix", static_cast<void*>(cam.viewToClip));
    p->Set("Latewarp.PrevRenderedWorldToViewMatrix", static_cast<void*>(cam.renderedWorldToView));
    p->Set("Latewarp.PrevRenderedViewToClipMatrix", static_cast<void*>(cam.renderedViewToClip));
    p->Set("Latewarp.DepthInverted", ctl->depthInverted ? 1u : 0u);
    p->Set("Latewarp.EvalFlags", 0u);
    p->Set("Latewarp.UsePremultiplyUIAlpha", 0u);
    p->Set("Latewarp.IsRenderedFrame", 0u);
    p->Set("Latewarp.FrameID", unsigned(m.frame));
    pfnResetCmd(wcmd, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(wcmd, &bi);
    vkCmdResetQueryPool(wcmd, qp, 0, 2);
    barrierAll(wcmd);  // the Linux side's writes, made visible by its fence + our submission order
    vkCmdWriteTimestamp(wcmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    r = ngx.EvaluateFeature(wcmd, feat, p, nullptr);
    vkCmdWriteTimestamp(wcmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    barrierAll(wcmd);
    vkEndCommandBuffer(wcmd);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &wcmd;
    pfnReset(C.dev, 1, &fence);
    vkQueueSubmit(C.queue, 1, &si, fence);
    pfnWait(C.dev, 1, &fence, VK_TRUE, UINT64_MAX);
    uint64_t ts[2] = {0, 0};
    vkGetQueryPoolResults(C.dev, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT);
    QueryPerformanceCounter(&t1);
    LwMsg d{kDone, unsigned(r), m.frame, unsigned(double(ts[1] - ts[0]) * C.tsPeriod * 1e-3),
            unsigned((t1.QuadPart - t0.QuadPart) * 1000000 / freq.QuadPart)};
    send(d);
  }
  std::printf("serve: quit\n");
  vkDeviceWaitIdle(C.dev);
  if (ngx.ReleaseFeature) ngx.ReleaseFeature(feat);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::string mode = "selftest", replayDir, outDir = ".", corePath, snippetDir;
  unsigned long long appId = 231313132ull;  // NVIDIA's public sample application id
  uint32_t W = 1280, H = 720;
  float yaw = 2.f, pitch = 0.f;
  int frames = 8;
  bool matrixBuffer = true, traceInit = false;
  std::string initHow = "auto";
  int shareFd = -1;
  bool exportT = false, spin = false;
  std::string ctrlPath, reqPath, donePath;
  unsigned long long shareSize = 0;
  uint32_t shareW = 0, shareH = 0;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--selftest") mode = "selftest";
    else if (a == "--replay") { mode = "replay"; replayDir = next(); }
    else if (a == "--size") std::sscanf(next().c_str(), "%ux%u", &W, &H);
    else if (a == "--yaw") yaw = std::strtof(next().c_str(), nullptr);
    else if (a == "--pitch") pitch = std::strtof(next().c_str(), nullptr);
    else if (a == "--frames") frames = std::atoi(next().c_str());
    else if (a == "--out") outDir = next();
    else if (a == "--core") corePath = next();
    else if (a == "--snippet-dir") snippetDir = next();
    else if (a == "--appid") appId = std::strtoull(next().c_str(), nullptr, 0);
    else if (a == "--no-matrix-buffer") matrixBuffer = false;
    else if (a == "--trace-init") traceInit = true;
    else if (a == "--init") initHow = next();
    else if (a == "--export-test") exportT = true;
    else if (a == "--spin") spin = true;
    else if (a == "--serve") {
      mode = "serve";
      ctrlPath = next(); reqPath = next(); donePath = next();
      std::sscanf(next().c_str(), "%u", &W);
      std::sscanf(next().c_str(), "%u", &H);
    }
    else if (a == "--share-test") {
      shareFd = std::atoi(next().c_str());
      shareSize = std::strtoull(next().c_str(), nullptr, 0);
      shareW = std::atoi(next().c_str());
      shareH = std::atoi(next().c_str());
    }
  }
  if (snippetDir.empty()) {
    char exe[MAX_PATH];
    GetModuleFileNameA(nullptr, exe, MAX_PATH);
    snippetDir = exe;
    snippetDir = snippetDir.substr(0, snippetDir.find_last_of("\\/"));
  }

  Frame fr;
  if (mode == "replay") {
    if (!loadReplay(replayDir, fr)) { std::printf("RESULT replay load failed (%s)\n", replayDir.c_str()); return 2; }
  } else {
    fr.w = W; fr.h = H;
    synth(fr);
  }
  std::printf("frame %ux%u fovy %.1f near %.3f far %.1f inverted %d hud %d\n", fr.w, fr.h, fr.fovy, fr.nearZ,
              fr.farZ, fr.depthInverted ? 1 : 0, fr.ui.empty() ? 0 : 1);

  if (!loadVulkan()) { std::printf("RESULT vulkan-1.dll not usable\n"); return 3; }
  if (!loadCore(corePath)) { std::printf("RESULT NGX core (_nvngx.dll) not found\n"); return 3; }

  unsigned ni = 0, nd = 0;
  const char** ie = nullptr;
  const char** de = nullptr;
  if (ngx.RequiredExtensions) ngx.RequiredExtensions(&ni, &ie, &nd, &de);
  std::vector<const char*> iexts(ie, ie + ni);
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "refrakt-lw-helper";
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  ici.enabledExtensionCount = uint32_t(iexts.size());
  ici.ppEnabledExtensionNames = iexts.data();
  if (vkCreateInstance(&ici, nullptr, &C.inst) != VK_SUCCESS) { std::printf("RESULT vkCreateInstance failed\n"); return 3; }
  loadInstanceFns();
  uint32_t np = 0;
  vkEnumeratePhysicalDevices(C.inst, &np, nullptr);
  std::vector<VkPhysicalDevice> pds(np);
  vkEnumeratePhysicalDevices(C.inst, &np, pds.data());
  for (auto pd : pds) {
    VkPhysicalDeviceProperties pp;
    vkGetPhysicalDeviceProperties(pd, &pp);
    if (pp.vendorID == 0x10DE) { C.phys = pd; C.tsPeriod = pp.limits.timestampPeriod; std::printf("GPU: %s\n", pp.deviceName); break; }
  }
  if (!C.phys) { std::printf("RESULT no NVIDIA GPU\n"); return 3; }
  vkGetPhysicalDeviceMemoryProperties(C.phys, &C.mem);
  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(C.phys, &nq, nullptr);
  std::vector<VkQueueFamilyProperties> qf(nq);
  vkGetPhysicalDeviceQueueFamilyProperties(C.phys, &nq, qf.data());
  for (uint32_t i = 0; i < nq; ++i) if (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { C.family = i; break; }
  uint32_t ne = 0;
  vkEnumerateDeviceExtensionProperties(C.phys, nullptr, &ne, nullptr);
  std::vector<VkExtensionProperties> avail(ne);
  vkEnumerateDeviceExtensionProperties(C.phys, nullptr, &ne, avail.data());
  std::vector<const char*> dexts;
  for (const char* e : {"VK_KHR_external_memory_win32", "VK_KHR_external_semaphore_win32"})
    if (hasExt(avail, e)) dexts.push_back(e);
    else std::printf("warning: %s not available\n", e);
  std::printf("NGX device exts:");
  for (unsigned i = 0; i < nd; ++i) {
    std::printf(" %s%s", de[i], hasExt(avail, de[i]) ? "" : "(missing)");
    if (hasExt(avail, de[i])) dexts.push_back(de[i]);
  }
  std::printf("\n");
  float prio = 1;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = C.family;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  f12.bufferDeviceAddress = VK_TRUE;
  f12.timelineSemaphore = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  f2.pNext = &f12;
  f2.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
  f2.features.shaderStorageImageReadWithoutFormat = VK_TRUE;
  f2.features.shaderInt16 = VK_TRUE;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = &f2;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = uint32_t(dexts.size());
  dci.ppEnabledExtensionNames = dexts.data();
  if (vkCreateDevice(C.phys, &dci, nullptr, &C.dev) != VK_SUCCESS) { std::printf("RESULT vkCreateDevice failed\n"); return 3; }
  vkGetDeviceQueue(C.dev, C.family, 0, &C.queue);
  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.queueFamilyIndex = C.family;
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  vkCreateCommandPool(C.dev, &pci, nullptr, &C.pool);
  if (shareFd >= 0) return shareTest(shareFd, shareSize, shareW, shareH);
  if (exportT) return exportTest(256, 256);

  // NGX init with the folder holding nvngx_latewarp.dll as the feature search path.
  std::wstring snipW = widen(snippetDir), dataW = widen(outDir);
  const wchar_t* paths[] = {snipW.c_str()};
  NVSDK_NGX_FeatureCommonInfo common{};
  common.PathListInfo.Path = paths;
  common.PathListInfo.Length = 1;
  common.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_ON;
  static InitParams ip;
  ip.trace = traceInit;
  NVSDK_NGX_Result r = NVSDK_NGX_Result_Fail;
  if (initHow != "init" && ngx.InitExt2)
    r = ngx.InitExt2(appId, dataW.c_str(), C.inst, C.phys, C.dev, gipa, gdpa, NVSDK_NGX_Version_API, &ip);
  if (!ok(r) && initHow != "ext2") {
    if (initHow == "auto") std::printf("init_ext2 = 0x%x %s, trying Init\n", unsigned(r), resName(r));
    r = ngx.Init(appId, dataW.c_str(), C.inst, C.phys, C.dev, gipa, gdpa, &common, NVSDK_NGX_Version_API);
  }
  std::printf("RESULT init(app %llu, snippets %s) = 0x%x %s\n", appId, snippetDir.c_str(), unsigned(r), resName(r));
  if (!ok(r)) return 4;
  if (ngx.GetCapabilityParameters) {
    NVSDK_NGX_Parameter* caps = nullptr;
    if (ok(ngx.GetCapabilityParameters(&caps)) && caps) {
      int avail = -1, init = 0, upd = -1;
      caps->Get("Latewarp.Available", &avail);
      caps->Get("Latewarp.FeatureInitResult", &init);
      caps->Get("Latewarp.NeedsUpdatedDriver", &upd);
      std::printf("caps: Latewarp.Available=%d init=0x%x(%s) needsDriver=%d\n", avail, unsigned(init),
                  resName(unsigned(init)), upd);
    }
  }
  if (mode == "serve") return serve(ctrlPath, reqPath, donePath, W, H, spin);

  Img hudless, depth, out, ui, backbuffer;
  bool hud = !fr.ui.empty() && !fr.finalImg.empty();
  if (!makeImage(hudless, VK_FORMAT_R8G8B8A8_UNORM, fr.w, fr.h, false) ||
      !makeImage(depth, VK_FORMAT_R32_SFLOAT, fr.w, fr.h, false) ||
      !makeImage(out, VK_FORMAT_R8G8B8A8_UNORM, fr.w, fr.h, true) ||
      (hud && (!makeImage(ui, VK_FORMAT_R8G8B8A8_UNORM, fr.w, fr.h, false) ||
               !makeImage(backbuffer, VK_FORMAT_R8G8B8A8_UNORM, fr.w, fr.h, false)))) {
    std::printf("RESULT image creation failed\n");
    return 5;
  }
  upload(hudless, fr.hudless.data(), fr.hudless.size());
  upload(depth, fr.depth.data(), fr.depth.size() * 4);
  if (hud) {
    upload(ui, fr.ui.data(), fr.ui.size());
    upload(backbuffer, fr.finalImg.data(), fr.finalImg.size());
  }
  {
    VkCommandBuffer cmd = begin();
    toGeneral(cmd, out);
    VkClearColorValue cv{};
    VkImageSubresourceRange rr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, out.image, VK_IMAGE_LAYOUT_GENERAL, &cv, 1, &rr);
    barrierAll(cmd);
    submitWait(cmd);
  }

  NVSDK_NGX_Parameter* p = nullptr;
  r = ngx.AllocateParameters(&p);
  if (!ok(r) || !p) { std::printf("RESULT allocate = 0x%x %s\n", unsigned(r), resName(r)); return 6; }
  p->Set(NVSDK_NGX_Parameter_CreationNodeMask, 1u);
  p->Set(NVSDK_NGX_Parameter_VisibilityNodeMask, 1u);
  p->Set("Latewarp.Output.Width", fr.w);
  p->Set("Latewarp.Output.Height", fr.h);
  NVSDK_NGX_Handle* feat = nullptr;
  VkCommandBuffer cmd = begin();
  r = ngx.CreateFeature1(C.dev, cmd, static_cast<NVSDK_NGX_Feature>(15), p, &feat);
  submitWait(cmd);
  std::printf("RESULT create(latewarp=15, %ux%u) = 0x%x %s\n", fr.w, fr.h, unsigned(r), resName(r));
  if (!ok(r) || !feat) return 6;

  // Cameras: rendered = identity view; target = turned by yaw/pitch.
  M4 proj = persp(fr.fovy, float(fr.w) / fr.h, fr.nearZ, fr.farZ, fr.depthInverted);
  M4 renderedV = ident(), targetV = view(yaw, pitch);
  M4 vpT = mul(targetV, proj), vpR = mul(renderedV, proj), ivpT{}, m{}, im{};
  inv4(vpT, ivpT);
  m = mul(ivpT, vpR);  // target clip -> rendered clip
  inv4(m, im);
  Buf mbuf;
  makeBuf(mbuf, 128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, true);
  std::memcpy(mbuf.map, m.m, 64);
  std::memcpy(static_cast<char*>(mbuf.map) + 64, im.m, 64);
  NVSDK_NGX_Resource_VK rMat{};
  rMat.Type = NVSDK_NGX_RESOURCE_VK_TYPE_VK_BUFFER;
  rMat.Resource.BufferInfo.Buffer = mbuf.buf;
  rMat.Resource.BufferInfo.SizeInBytes = 128;

  VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qpi.queryCount = 2;
  VkQueryPool qp;
  vkCreateQueryPool(C.dev, &qpi, nullptr, &qp);

  NVSDK_NGX_Resource_VK rH = hudless.res(), rD = depth.res(), rO = out.res(), rU{}, rB{};
  if (hud) { rU = ui.res(); rB = backbuffer.res(); }
  double sumMs = 0, minMs = 1e9;
  int good = 0;
  for (int fidx = 0; fidx < frames; ++fidx) {
    p->Set("Latewarp.HudlessColor", static_cast<void*>(&rH));
    p->Set("Depth", static_cast<void*>(&rD));
    p->Set("Output", static_cast<void*>(&rO));
    p->Set("MotionVectors", static_cast<void*>(nullptr));
    p->Set("Latewarp.NoWarpMask", static_cast<void*>(nullptr));
    p->Set("Latewarp.Backbuffer", hud ? static_cast<void*>(&rB) : nullptr);
    p->Set("Latewarp.UIColorAlpha", hud ? static_cast<void*>(&rU) : nullptr);
    setSubrect(p, "Latewarp.HudlessColor", fr.w, fr.h);
    setSubrect(p, "Latewarp.Depth", fr.w, fr.h);
    setSubrect(p, "Latewarp.Output", fr.w, fr.h);
    setSubrect(p, "Latewarp.Backbuffer", fr.w, fr.h);
    setSubrect(p, "Latewarp.UIColorAlpha", fr.w, fr.h);
    setSubrect(p, "Latewarp.NoWarpMask", 0, 0);
    p->Set("Latewarp.MatrixBuffer", matrixBuffer ? static_cast<void*>(&rMat) : nullptr);
    p->Set("Latewarp.WorldToViewMatrix", static_cast<void*>(targetV.m));
    p->Set("Latewarp.ViewToClipMatrix", static_cast<void*>(proj.m));
    p->Set("Latewarp.PrevRenderedWorldToViewMatrix", static_cast<void*>(renderedV.m));
    p->Set("Latewarp.PrevRenderedViewToClipMatrix", static_cast<void*>(proj.m));
    p->Set("Latewarp.DepthInverted", fr.depthInverted ? 1u : 0u);
    p->Set("Latewarp.EvalFlags", 0u);
    p->Set("Latewarp.UsePremultiplyUIAlpha", 0u);
    p->Set("Latewarp.IsRenderedFrame", 0u);
    p->Set("Latewarp.FrameID", unsigned(fidx + 1));
    cmd = begin();
    vkCmdResetQueryPool(cmd, qp, 0, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    r = ngx.EvaluateFeature(cmd, feat, p, nullptr);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    bool sub = submitWait(cmd);
    uint64_t ts[2] = {0, 0};
    vkGetQueryPoolResults(C.dev, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    double ms = double(ts[1] - ts[0]) * C.tsPeriod * 1e-6;
    std::printf("RESULT evaluate[%d] = 0x%x %s submit=%s gpu=%.3f ms\n", fidx, unsigned(r), resName(r),
                sub ? "ok" : "FAIL", ms);
    if (ok(r) && sub) {
      ++good;
      if (fidx > 0) { sumMs += ms; minMs = std::min(minMs, ms); }
    }
  }
  auto px = download(out, 4);
  writePpm(outDir + "\\in.ppm", fr.hudless, fr.w, fr.h);
  writePpm(outDir + (hud ? "\\warped_hud.ppm" : "\\warped.ppm"), px, fr.w, fr.h);
  if (hud) writePpm(outDir + "\\final.ppm", fr.finalImg, fr.w, fr.h);
  // Quick numeric check: mean abs difference input vs output (0 = nothing happened).
  double diff = 0;
  size_t nz = 0;
  for (size_t i = 0; i < px.size(); i += 4) {
    for (int c = 0; c < 3; ++c) diff += std::abs(int(px[i + c]) - int(fr.hudless[i + c]));
    nz += (px[i] | px[i + 1] | px[i + 2]) != 0;
  }
  std::printf("RESULT summary evaluated=%d/%d gpu_mean=%.3f ms gpu_min=%.3f ms mean_abs_diff=%.2f nonblack=%.1f%%\n",
              good, frames, frames > 1 ? sumMs / std::max(1, good - 1) : 0.0, minMs, diff / (px.size() / 4 * 3),
              100.0 * nz / (px.size() / 4));
  vkDeviceWaitIdle(C.dev);
  if (ngx.ReleaseFeature) ngx.ReleaseFeature(feat);
  return good == frames ? 0 : 7;
}
