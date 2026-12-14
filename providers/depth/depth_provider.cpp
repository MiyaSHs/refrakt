// SPDX-License-Identifier: MIT-0
#include "depth_provider.h"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "refrakt/config.h"
#include "refrakt/fps_target.h"
#include "refrakt/log.h"
#include <refrakt/resources.h>  // ShaderCache::vkCache (shared on-disk pipeline cache)

namespace refrakt::depth {

namespace {
const uint32_t kDownSpv[] = {
#include "depth_downscale.comp.inc"
};
const uint32_t kUpSpv[] = {
#include "depth_upsample.comp.inc"
};
const uint32_t kTmpSpv[] = {
#include "depth_temporal.comp.inc"
};
const uint32_t kTstatsSpv[] = {
#include "depth_tstats.comp.inc"
};
const uint32_t kTsolveSpv[] = {
#include "depth_tsolve.comp.inc"
};
const uint32_t kTblendSpv[] = {
#include "depth_tblend.comp.inc"
};
const uint32_t kWarpSpv[] = {
#include "depth_warp.comp.inc"
};
const uint32_t kCuSpv[] = {
#include "depth_catchup.comp.inc"
};
const uint32_t kNfSpv[] = {
#include "depth_nearfar.comp.inc"
};

struct DownPC {
  int32_t srcW, srcH, dstW, dstH;
  uint32_t dstOffsetWords;
};
struct UpPC {
  int32_t outW, outH, lowW, lowH;
  float sigmaSpatial, sigmaRange, refine, edgeTol;
  float sceneInvRatio;  // -> depth.2 G
  uint32_t lowHasCount;  // low input is the temporal history (G = sample count, 0 = warp hole)
  float edgeExtend;      // wide near/far ([depth] edge_radius): cap past the footprint max, x spread
  uint32_t edgeRadius;   // 0 = off
  float edgeExtendFar;   // same past the footprint min
};
struct NfPC {  // depth_nearfar.comp
  int32_t lowW, lowH, radius, pad;
};
struct WarpPC {  // depth_warp.comp
  int32_t lowW, lowH, fullW, fullH;
  float colorTol, edgeTol;
  uint32_t hasConf, statsBase, first;
};
struct CuPC {  // depth_catchup.comp
  int32_t lowW, lowH, fullW, fullH;
  uint32_t mode, first;
};
struct TmpPC {
  int32_t w, h;
  float histWeight, reject;
  uint32_t hasMotion, hasConf, reset;
};
struct TfPC {  // depth_tcommon.glsl
  int32_t lowW, lowH, fullW, fullH;
  float strength, colorTol, depthTol, gradTol, robust, damp, minStable, maxCount;
  uint32_t hasMotion, hasConf, reset, groups;
};
static_assert(sizeof(TfPC) == 64);
constexpr uint32_t kTfPartialBase = 8;  // floats before the per-workgroup partials (8 floats each)

uint32_t envU(const char* n, uint32_t def) {
  const char* e = getenv(n);
  return e && *e ? uint32_t(strtoul(e, nullptr, 10)) : def;
}
// Interval of the periodic stats log lines (s); REFRAKT_DEPTH_STAT_SECS (tools, short replays).
double statSecs() {
  static const double v = [] {
    const char* e = getenv("REFRAKT_DEPTH_STAT_SECS");
    const double x = e && *e ? strtod(e, nullptr) : 0.0;
    return x > 0.0 ? x : 5.0;
  }();
  return v;
}
uint32_t round14(uint32_t v) { return std::max(14u, (v + 7) / 14 * 14); }

uint16_t floatToHalf(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t e = int32_t((x >> 23) & 0xff) - 127 + 15;
  uint32_t m = x & 0x7fffffu;
  if (e <= 0) return uint16_t(sign);
  if (e >= 31) return uint16_t(sign | 0x7c00u);
  return uint16_t(sign | (uint32_t(e) << 10) | (m >> 13));
}
float halfToFloat(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ffu;
  float v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? INFINITY : std::ldexp(float(m | 0x400u), int(e) - 25);
  float out;
  uint32_t bits;
  memcpy(&bits, &v, 4);
  bits |= sign;
  memcpy(&out, &bits, 4);
  return out;
}

// Minimal .npy reader: little-endian float16/float32, shape (H, W) or (H, W, C); channel 0.
bool readNpy(const char* path, std::vector<float>& out, uint32_t& w, uint32_t& h) {
  std::ifstream f(path, std::ios::binary);
  char magic[8];
  if (!f.read(magic, 8) || memcmp(magic, "\x93NUMPY", 6) != 0) return false;
  uint32_t hl = 0;
  if (magic[6] == 1) {
    uint16_t v;
    f.read(reinterpret_cast<char*>(&v), 2);
    hl = v;
  } else {
    f.read(reinterpret_cast<char*>(&hl), 4);
  }
  std::string hdr(hl, ' ');
  if (!f.read(hdr.data(), hl)) return false;
  const bool f16 = hdr.find("<f2") != std::string::npos, f32 = hdr.find("<f4") != std::string::npos;
  if ((!f16 && !f32) || hdr.find("'fortran_order': True") != std::string::npos) return false;
  const size_t sp = hdr.find("'shape': (");
  if (sp == std::string::npos) return false;
  uint32_t dims[3] = {0, 0, 1};
  int nd = 0;
  for (const char* c = hdr.c_str() + sp + 10; *c && *c != ')' && nd < 3; ++c)
    if (*c >= '0' && *c <= '9') dims[nd++] = uint32_t(strtoul(c, const_cast<char**>(&c), 10)), --c;
  if (nd < 2) return false;
  h = dims[0], w = dims[1];
  const uint32_t ch = nd == 3 ? dims[2] : 1, bpe = f16 ? 2 : 4;
  std::vector<char> raw(size_t(w) * h * ch * bpe);
  if (!f.read(raw.data(), std::streamsize(raw.size()))) return false;
  out.resize(size_t(w) * h);
  for (size_t i = 0; i < out.size(); ++i) {
    const char* p = raw.data() + i * ch * bpe;
    if (f16) {
      uint16_t v;
      memcpy(&v, p, 2);
      out[i] = halfToFloat(v);
    } else {
      memcpy(&out[i], p, 4);
    }
  }
  return true;
}
}  // namespace

// Weak default: the layer must provide the real one (see vk_glue.h).
__attribute__((weak)) bool depthQueryVkHost(const FrameContext&, VkHost&) { return false; }

#define DEPTH_FNS(X)                                                                                  \
  X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements) X(AllocateMemory) X(FreeMemory)     \
  X(BindBufferMemory) X(MapMemory) X(UnmapMemory) X(CreateImage) X(DestroyImage)                      \
  X(GetImageMemoryRequirements) X(BindImageMemory) X(CreateImageView) X(DestroyImageView)             \
  X(CreateSampler) X(DestroySampler) X(CreateEvent) X(DestroyEvent) X(GetEventStatus) X(ResetEvent)   \
  X(CmdSetEvent) X(CreateShaderModule) X(DestroyShaderModule) X(CreateDescriptorSetLayout)            \
  X(DestroyDescriptorSetLayout) X(CreatePipelineLayout) X(DestroyPipelineLayout)                      \
  X(CreateComputePipelines) X(DestroyPipeline) X(CreateDescriptorPool) X(DestroyDescriptorPool)       \
  X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CmdBindPipeline) X(CmdBindDescriptorSets)       \
  X(CmdPushConstants) X(CmdDispatch) X(CmdPipelineBarrier) X(CmdCopyBufferToImage) X(CmdCopyImage) X(CmdCopyBuffer) X(CmdFillBuffer) X(DeviceWaitIdle)

struct DepthProvider::Fn {
#define DECL(n) PFN_vk##n n = nullptr;
  DEPTH_FNS(DECL)
#undef DECL
  PFN_vkGetMemoryFdKHR GetMemoryFdKHR = nullptr;
};

DepthProvider::~DepthProvider() { destroyAll(); }

bool DepthProvider::loadFunctions() {
  fn_ = std::make_unique<Fn>();
  bool ok = true;
#define LOAD(n)                                                                              \
  fn_->n = reinterpret_cast<PFN_vk##n>(host_.getDeviceProcAddr(dev_, "vk" #n));             \
  if (!fn_->n) {                                                                             \
    log(Level::Error, "depth: missing vk" #n);                                               \
    ok = false;                                                                              \
  }
  DEPTH_FNS(LOAD)
#undef LOAD
  if (host_.externalMemoryFd)
    fn_->GetMemoryFdKHR = reinterpret_cast<PFN_vkGetMemoryFdKHR>(host_.getDeviceProcAddr(dev_, "vkGetMemoryFdKHR"));
  return ok;
}

int32_t DepthProvider::memoryType(uint32_t bits, VkMemoryPropertyFlags want) const {
  for (uint32_t i = 0; i < host_.memProps.memoryTypeCount; ++i)
    if ((bits & (1u << i)) && (host_.memProps.memoryTypes[i].propertyFlags & want) == want) return int32_t(i);
  return -1;
}

bool DepthProvider::createPipelines() {
  auto& f = *fn_;
  auto makeDsl = [&](std::initializer_list<VkDescriptorType> types, VkDescriptorSetLayout& out) {
    VkDescriptorSetLayoutBinding b[10]{};
    uint32_t n = 0;
    for (auto t : types) {
      b[n].binding = n;
      b[n].descriptorType = t;
      b[n].descriptorCount = 1;
      b[n].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
      ++n;
    }
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.bindingCount = n;
    ci.pBindings = b;
    return f.CreateDescriptorSetLayout(dev_, &ci, nullptr, &out) == VK_SUCCESS;
  };
  auto makePipe = [&](const uint32_t* code, size_t bytes, VkDescriptorSetLayout dsl, uint32_t pcSize,
                      VkPipelineLayout& pl, VkPipeline& p) {
    VkPushConstantRange r{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.setLayoutCount = 1;
    lci.pSetLayouts = &dsl;
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &r;
    if (f.CreatePipelineLayout(dev_, &lci, nullptr, &pl) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo sci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sci.codeSize = bytes;
    sci.pCode = code;
    VkShaderModule m;
    if (f.CreateShaderModule(dev_, &sci, nullptr, &m) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m,
                 "main", nullptr};
    pci.layout = pl;
    VkResult res = f.CreateComputePipelines(dev_, pcache_, 1, &pci, nullptr, &p);
    f.DestroyShaderModule(dev_, m, nullptr);
    return res == VK_SUCCESS;
  };
  if (!makeDsl({VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, dslDown_) ||
      !makeDsl({VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
               dslUp_) ||
      !makeDsl({VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}, dslNf_) ||
      !makePipe(kNfSpv, sizeof kNfSpv, dslNf_, sizeof(NfPC), plNf_, pNf_) ||
      !makePipe(kDownSpv, sizeof kDownSpv, dslDown_, sizeof(DownPC), plDown_, pDown_) ||
      !makePipe(kUpSpv, sizeof kUpSpv, dslUp_, sizeof(UpPC), plUp_, pUp_) ||
      !makeDsl({VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
               dslTmp_) ||
      !makePipe(kTmpSpv, sizeof kTmpSpv, dslTmp_, sizeof(TmpPC), plTmp_, pTmp_))
    return false;
  {
    const auto S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    // the three passes share one layout (makePipe creates one each; keep the last)
    VkPipelineLayout tmp = VK_NULL_HANDLE;
    if (!makeDsl({S, S, S, S, S, S, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}, dslTf_) ||
        !makePipe(kTstatsSpv, sizeof kTstatsSpv, dslTf_, sizeof(TfPC), tmp, pTstats_))
      return false;
    f.DestroyPipelineLayout(dev_, tmp, nullptr);
    tmp = VK_NULL_HANDLE;
    if (!makePipe(kTsolveSpv, sizeof kTsolveSpv, dslTf_, sizeof(TfPC), tmp, pTsolve_)) return false;
    f.DestroyPipelineLayout(dev_, tmp, nullptr);
    if (!makePipe(kTblendSpv, sizeof kTblendSpv, dslTf_, sizeof(TfPC), plTf_, pTblend_)) return false;
    const auto I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    if (!makeDsl({S, S, I, S, S, I, I, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, S, I}, dslWarp_) ||
        !makePipe(kWarpSpv, sizeof kWarpSpv, dslWarp_, sizeof(WarpPC), plWarp_, pWarp_))
      return false;
    if (!makeDsl({S, S, S, S, I, I, I}, dslCu_) ||
        !makePipe(kCuSpv, sizeof kCuSpv, dslCu_, sizeof(CuPC), plCu_, pCu_))
      return false;
  }

  VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 13 * kRing + 3 * kCuSets},
                                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * kRing},
                                {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 18 * kRing + 4 * kCuSets}};
  VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pci.maxSets = 6 * kRing + kCuSets;
  pci.poolSizeCount = 3;
  pci.pPoolSizes = ps;
  if (f.CreateDescriptorPool(dev_, &pci, nullptr, &pool_) != VK_SUCCESS) return false;
  std::array<VkDescriptorSetLayout, kRing> l1, l2;
  l1.fill(dslDown_);
  l2.fill(dslUp_);
  VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool = pool_;
  ai.descriptorSetCount = kRing;
  ai.pSetLayouts = l1.data();
  if (f.AllocateDescriptorSets(dev_, &ai, setsDown_.data()) != VK_SUCCESS) return false;
  ai.pSetLayouts = l2.data();
  if (f.AllocateDescriptorSets(dev_, &ai, setsUp_.data()) != VK_SUCCESS) return false;
  std::array<VkDescriptorSetLayout, kRing> l3;
  l3.fill(dslTmp_);
  ai.pSetLayouts = l3.data();
  if (f.AllocateDescriptorSets(dev_, &ai, setsTmp_.data()) != VK_SUCCESS) return false;
  std::array<VkDescriptorSetLayout, kRing> l4;
  l4.fill(dslTf_);
  ai.pSetLayouts = l4.data();
  if (f.AllocateDescriptorSets(dev_, &ai, setsTf_.data()) != VK_SUCCESS) return false;
  std::array<VkDescriptorSetLayout, kRing> l5;
  l5.fill(dslWarp_);
  ai.pSetLayouts = l5.data();
  if (f.AllocateDescriptorSets(dev_, &ai, setsWarp_.data()) != VK_SUCCESS) return false;
  std::array<VkDescriptorSetLayout, kRing> l7;
  l7.fill(dslNf_);
  ai.pSetLayouts = l7.data();
  if (f.AllocateDescriptorSets(dev_, &ai, setsNf_.data()) != VK_SUCCESS) return false;
  std::array<VkDescriptorSetLayout, kCuSets> l6;
  l6.fill(dslCu_);
  ai.descriptorSetCount = kCuSets;
  ai.pSetLayouts = l6.data();
  if (f.AllocateDescriptorSets(dev_, &ai, setsCu_.data()) != VK_SUCCESS) return false;

  VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  si.magFilter = si.minFilter = VK_FILTER_LINEAR;
  si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  si.maxLod = 0;
  if (f.CreateSampler(dev_, &si, nullptr, &sampler_) != VK_SUCCESS) return false;
  for (auto& e : events_) {
    VkEventCreateInfo ei{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
    if (f.CreateEvent(dev_, &ei, nullptr, &e) != VK_SUCCESS) return false;
  }
  return true;
}

bool DepthProvider::init(FrameContext& ctx) {
  dev_ = ctx.device;
  pcache_ = ctx.shaders ? ctx.shaders->vkCache() : VK_NULL_HANDLE;
  if (!depthQueryVkHost(ctx, host_) || !host_.getDeviceProcAddr) {
    log(Level::Warn, "depth: layer glue depthQueryVkHost() not available, provider disabled");
    return false;
  }
  cfg_ = std::make_unique<ConfigWatcher>();
  updateSettings(true);
  if (!loadFunctions() || !createPipelines()) {
    log(Level::Error, "depth: pipeline creation failed, provider disabled");
    destroyAll();
    return false;
  }
  return true;
}

bool DepthProvider::createImage(Img& img, VkFormat fmt, VkExtent2D ext, VkImageUsageFlags usage) {
  auto& f = *fn_;
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = fmt;
  ci.extent = {ext.width, ext.height, 1};
  ci.mipLevels = ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = usage;
  ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (f.CreateImage(dev_, &ci, nullptr, &img.image) != VK_SUCCESS) return false;
  VkMemoryRequirements req;
  f.GetImageMemoryRequirements(dev_, img.image, &req);
  int32_t t = memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (t < 0) return false;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, uint32_t(t)};
  if (f.AllocateMemory(dev_, &ai, nullptr, &img.mem) != VK_SUCCESS) return false;
  if (f.BindImageMemory(dev_, img.image, img.mem, 0) != VK_SUCCESS) return false;
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = img.image;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = fmt;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  img.initialized = false;
  return f.CreateImageView(dev_, &vi, nullptr, &img.view) == VK_SUCCESS;
}

void DepthProvider::destroyImage(Img& img) {
  if (!fn_) return;
  if (img.view) fn_->DestroyImageView(dev_, img.view, nullptr);
  if (img.image) fn_->DestroyImage(dev_, img.image, nullptr);
  if (img.mem) fn_->FreeMemory(dev_, img.mem, nullptr);
  img = Img{};
}

bool DepthProvider::createExchange(bool hostTransport) {
  auto& f = *fn_;
  xsize_ = rdp_layout(mw_, mh_, kSlots, inOff_, outOff_);
  host_transport_ = hostTransport;

  VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.pNext = hostTransport ? nullptr : &ext;
  bi.size = xsize_;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (f.CreateBuffer(dev_, &bi, nullptr, &xbuf_) != VK_SUCCESS) return false;
  VkMemoryRequirements req;
  f.GetBufferMemoryRequirements(dev_, xbuf_, &req);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = req.size;
  VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  int32_t t;
  if (hostTransport) {
    t = memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                           VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (t < 0)
      t = memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  } else {
    ded.buffer = xbuf_;
    exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    exp.pNext = &ded;
    ai.pNext = &exp;
    t = memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  }
  if (t < 0) return false;
  ai.memoryTypeIndex = uint32_t(t);
  if (f.AllocateMemory(dev_, &ai, nullptr, &xmem_) != VK_SUCCESS) return false;
  if (f.BindBufferMemory(dev_, xbuf_, xmem_, 0) != VK_SUCCESS) return false;
  xalloc_ = req.size;

  if (hostTransport) {
    void* p = nullptr;
    if (f.MapMemory(dev_, xmem_, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) return false;
    xmap_ = static_cast<uint8_t*>(p);
    memfd_ = memfd_create("refrakt-depth", MFD_CLOEXEC);
    if (memfd_ < 0 || ftruncate(memfd_, off_t(xsize_)) != 0) return false;
    void* s = mmap(nullptr, xsize_, PROT_READ | PROT_WRITE, MAP_SHARED, memfd_, 0);
    if (s == MAP_FAILED) return false;
    shm_ = static_cast<uint8_t*>(s);
  } else {
    VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    gi.memory = xmem_;
    gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    if (f.GetMemoryFdKHR(dev_, &gi, &memfd_) != VK_SUCCESS) return false;
  }
  return true;
}

void DepthProvider::startClient() {
  DepthClient::Config c;
  c.socketPath = depthdSocketPath();
  rdp_hello& h = c.hello;
  h.width = mw_;
  h.height = mh_;
  h.transport = host_transport_ ? RDP_TRANSPORT_HOST_FD : RDP_TRANSPORT_VK_OPAQUE_FD;
  h.flags = host_transport_ ? 0 : RDP_HELLO_FLAG_DEDICATED;
  h.slots = kSlots;
  h.mem_size = host_transport_ ? xsize_ : xalloc_;
  for (uint32_t s = 0; s < kSlots; ++s) {
    h.in_offset[s] = inOff_[s];
    h.out_offset[s] = outOff_[s];
  }
  memcpy(h.device_uuid, host_.deviceUUID, 16);
  c.memfd = memfd_;
  memfd_ = -1;  // owned by the client now
  VkDevice dev = dev_;
  PFN_vkGetEventStatus getStatus = fn_->GetEventStatus;
  auto events = events_;
  c.inputReady = [dev, getStatus, events](uint32_t s) { return getStatus(dev, events[s]) == VK_EVENT_SET; };
  if (host_transport_) {
    const size_t inBytes = size_t(mw_) * mh_ * 4, outBytes = size_t(mw_) * mh_ * 2;
    uint8_t *vk = xmap_, *sh = shm_;
    std::array<uint64_t, kSlots> in{}, out{};
    std::copy_n(inOff_, kSlots, in.begin());
    std::copy_n(outOff_, kSlots, out.begin());
    c.beforeSend = [=](uint32_t s) { memcpy(sh + in[s], vk + in[s], inBytes); };
    c.afterDone = [=](uint32_t s) { memcpy(vk + out[s], sh + out[s], outBytes); };
  }
  client_.start(std::move(c));
}

void DepthProvider::destroySized() {
  client_.stop();
  if (!fn_) return;
  if (xbuf_ || low_.image) fn_->DeviceWaitIdle(dev_);  // only on resize / teardown
  destroyImage(low_);
  destroyImage(guide_[0]);
  destroyImage(guide_[1]);
  destroyImage(tfHist_[0]);
  destroyImage(tfHist_[1]);
  tfValid_ = false;
  if (tfBuf_) fn_->DestroyBuffer(dev_, tfBuf_, nullptr), tfBuf_ = VK_NULL_HANDLE;
  if (tfMem_) fn_->FreeMemory(dev_, tfMem_, nullptr), tfMem_ = VK_NULL_HANDLE;
  destroyImage(offImg_[0]);
  destroyImage(offImg_[1]);
  warping_ = false;
  for (auto& pair : cuOff_)
    for (Img& im : pair) destroyImage(im);
  destroyImage(cuLow_);
  destroyImage(cuGuide_);
  cuOk_.fill(false);
  cuFrames_.fill(0);
  if (statMap_) fn_->UnmapMemory(dev_, statMem_), statMap_ = nullptr;
  if (statBuf_) fn_->DestroyBuffer(dev_, statBuf_, nullptr), statBuf_ = VK_NULL_HANDLE;
  if (statDev_) fn_->DestroyBuffer(dev_, statDev_, nullptr), statDev_ = VK_NULL_HANDLE;
  if (statDevMem_) fn_->FreeMemory(dev_, statDevMem_, nullptr), statDevMem_ = VK_NULL_HANDLE;
  if (statMem_) fn_->FreeMemory(dev_, statMem_, nullptr), statMem_ = VK_NULL_HANDLE;
  statWarp_.fill(false);
  rateCtl_.reset();
  destroyImage(full_);
  destroyImage(conf_);
  destroyImage(nf_);
  destroyImage(smooth_[0]);
  destroyImage(smooth_[1]);
  smoothValid_ = false;
  if (shm_) munmap(shm_, xsize_), shm_ = nullptr;
  if (memfd_ >= 0) close(memfd_), memfd_ = -1;
  if (xmap_) fn_->UnmapMemory(dev_, xmem_), xmap_ = nullptr;
  if (xbuf_) fn_->DestroyBuffer(dev_, xbuf_, nullptr), xbuf_ = VK_NULL_HANDLE;
  if (xmem_) fn_->FreeMemory(dev_, xmem_, nullptr), xmem_ = VK_NULL_HANDLE;
  for (uint32_t s = 0; s < kSlots; ++s) {
    slots_[s] = Slot::Free;
    if (events_[s]) fn_->ResetEvent(dev_, events_[s]);
  }
  hasDepth_ = false;
  colorExt_ = {0, 0};
}

void DepthProvider::destroyAll() {
  destroySized();
  if (!fn_) return;
  auto& f = *fn_;
  for (auto& e : events_)
    if (e) f.DestroyEvent(dev_, e, nullptr), e = VK_NULL_HANDLE;
  if (sampler_) f.DestroySampler(dev_, sampler_, nullptr), sampler_ = VK_NULL_HANDLE;
  if (pool_) f.DestroyDescriptorPool(dev_, pool_, nullptr), pool_ = VK_NULL_HANDLE;
  if (pDown_) f.DestroyPipeline(dev_, pDown_, nullptr), pDown_ = VK_NULL_HANDLE;
  if (pUp_) f.DestroyPipeline(dev_, pUp_, nullptr), pUp_ = VK_NULL_HANDLE;
  if (pTmp_) f.DestroyPipeline(dev_, pTmp_, nullptr), pTmp_ = VK_NULL_HANDLE;
  for (VkPipeline* p : {&pTstats_, &pTsolve_, &pTblend_})
    if (*p) f.DestroyPipeline(dev_, *p, nullptr), *p = VK_NULL_HANDLE;
  if (plTf_) f.DestroyPipelineLayout(dev_, plTf_, nullptr), plTf_ = VK_NULL_HANDLE;
  if (pWarp_) f.DestroyPipeline(dev_, pWarp_, nullptr), pWarp_ = VK_NULL_HANDLE;
  if (pCu_) f.DestroyPipeline(dev_, pCu_, nullptr), pCu_ = VK_NULL_HANDLE;
  if (pNf_) f.DestroyPipeline(dev_, pNf_, nullptr), pNf_ = VK_NULL_HANDLE;
  if (plNf_) f.DestroyPipelineLayout(dev_, plNf_, nullptr), plNf_ = VK_NULL_HANDLE;
  if (dslNf_) f.DestroyDescriptorSetLayout(dev_, dslNf_, nullptr), dslNf_ = VK_NULL_HANDLE;
  if (plCu_) f.DestroyPipelineLayout(dev_, plCu_, nullptr), plCu_ = VK_NULL_HANDLE;
  if (dslCu_) f.DestroyDescriptorSetLayout(dev_, dslCu_, nullptr), dslCu_ = VK_NULL_HANDLE;
  if (plWarp_) f.DestroyPipelineLayout(dev_, plWarp_, nullptr), plWarp_ = VK_NULL_HANDLE;
  if (dslWarp_) f.DestroyDescriptorSetLayout(dev_, dslWarp_, nullptr), dslWarp_ = VK_NULL_HANDLE;
  if (dslTf_) f.DestroyDescriptorSetLayout(dev_, dslTf_, nullptr), dslTf_ = VK_NULL_HANDLE;
  if (plTmp_) f.DestroyPipelineLayout(dev_, plTmp_, nullptr), plTmp_ = VK_NULL_HANDLE;
  if (dslTmp_) f.DestroyDescriptorSetLayout(dev_, dslTmp_, nullptr), dslTmp_ = VK_NULL_HANDLE;
  if (plDown_) f.DestroyPipelineLayout(dev_, plDown_, nullptr), plDown_ = VK_NULL_HANDLE;
  if (plUp_) f.DestroyPipelineLayout(dev_, plUp_, nullptr), plUp_ = VK_NULL_HANDLE;
  if (dslDown_) f.DestroyDescriptorSetLayout(dev_, dslDown_, nullptr), dslDown_ = VK_NULL_HANDLE;
  if (dslUp_) f.DestroyDescriptorSetLayout(dev_, dslUp_, nullptr), dslUp_ = VK_NULL_HANDLE;
  fn_.reset();
}

bool DepthProvider::rebuild(FrameContext& ctx, bool hostTransport) {
  destroySized();
  colorExt_ = ctx.color.extent;
  mw_ = round14(envU("REFRAKT_DEPTH_WIDTH", 518));
  mh_ = round14(uint32_t(double(mw_) * colorExt_.height / std::max(1u, colorExt_.width) + 0.5));
  const char* depthFile = getenv("REFRAKT_DEPTH_FILE");
  fileMode_ = depthFile && *depthFile;
  if (fileMode_) hostTransport = true;
  bool canExport = host_.externalMemoryFd && fn_->GetMemoryFdKHR && !getenv("REFRAKT_DEPTH_SHM");
  if (!hostTransport && !canExport) hostTransport = true;
  if (!createExchange(hostTransport) ||
      !createImage(low_, VK_FORMAT_R16_SFLOAT, {mw_, mh_}, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT) ||
      !createImage(guide_[0], VK_FORMAT_R8G8B8A8_UNORM, {mw_, mh_},
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT) ||
      !createImage(guide_[1], VK_FORMAT_R8G8B8A8_UNORM, {mw_, mh_},
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT) ||
      !createImage(tfHist_[0], VK_FORMAT_R16G16_SFLOAT, {mw_, mh_}, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) ||
      !createImage(tfHist_[1], VK_FORMAT_R16G16_SFLOAT, {mw_, mh_}, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) ||
      !createTfBuffer() || !createStatsBuffer() ||
      !createImage(offImg_[0], VK_FORMAT_R32G32_SFLOAT, {mw_, mh_}, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) ||
      !createImage(offImg_[1], VK_FORMAT_R32G32_SFLOAT, {mw_, mh_}, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) ||
      !createImage(cuOff_[0][0], VK_FORMAT_R32G32_SFLOAT, {mw_, mh_}, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) ||
      !createImage(cuOff_[0][1], VK_FORMAT_R32G32_SFLOAT, {mw_, mh_}, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) ||
      !createImage(cuOff_[1][0], VK_FORMAT_R32G32_SFLOAT, {mw_, mh_}, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) ||
      !createImage(cuOff_[1][1], VK_FORMAT_R32G32_SFLOAT, {mw_, mh_}, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) ||
      !createImage(cuLow_, VK_FORMAT_R16_SFLOAT, {mw_, mh_}, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
      !createImage(cuGuide_, VK_FORMAT_R8G8B8A8_UNORM, {mw_, mh_},
                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
      !createImage(full_, VK_FORMAT_R16_SFLOAT, colorExt_,
                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
      !createImage(conf_, VK_FORMAT_R16G16_SFLOAT, colorExt_,
                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
      !createImage(nf_, VK_FORMAT_R16G16_SFLOAT, {mw_, mh_}, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) ||
      !createImage(smooth_[0], VK_FORMAT_R16_SFLOAT, colorExt_,
                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
      !createImage(smooth_[1], VK_FORMAT_R16_SFLOAT, colorExt_,
                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
    log(Level::Error, "depth: resource creation failed (%ux%u model, %s transport)", mw_, mh_,
        hostTransport ? "shm" : "opaque-fd");
    destroySized();
    colorExt_ = ctx.color.extent;  // don't retry every frame
    return false;
  }
  out_ = ImageRef{full_.image, full_.view, VK_FORMAT_R16_SFLOAT, colorExt_, VK_IMAGE_LAYOUT_GENERAL};
  confOut_ = ImageRef{conf_.image, conf_.view, VK_FORMAT_R16G16_SFLOAT, colorExt_, VK_IMAGE_LAYOUT_GENERAL};
  log(Level::Info, "depth: model %ux%u, working %ux%u, %s transport", mw_, mh_, colorExt_.width, colorExt_.height,
      hostTransport ? "shm" : "opaque-fd");
  if (fileMode_) {
    if (!loadDepthFile(depthFile)) {
      log(Level::Error, "depth: REFRAKT_DEPTH_FILE=%s: expected a float16/float32 .npy (H x W [x C])", depthFile);
      broken_ = true;
    }
    return true;
  }
  startClient();
  return true;
}

// Debug / QA: a fixed inverse-depth map (e.g. a REFRAKT_DUMP depth.npy) instead of
// refraktd. Resampled to the model size and written into every slot's output; the
// guide (colour) is still taken from the live frame, so the guided upsample works.
bool DepthProvider::loadDepthFile(const char* path) {
  std::vector<float> src;
  uint32_t sw = 0, sh = 0;
  if (!readNpy(path, src, sw, sh) || !sw || !sh || !xmap_) return false;
  for (uint32_t s = 0; s < kSlots; ++s) {
    auto* dst = reinterpret_cast<uint16_t*>(xmap_ + outOff_[s]);
    for (uint32_t y = 0; y < mh_; ++y)
      for (uint32_t x = 0; x < mw_; ++x) {
        const uint32_t sx = std::min(sw - 1, uint32_t((x + 0.5) * sw / mw_));
        const uint32_t sy = std::min(sh - 1, uint32_t((y + 0.5) * sh / mh_));
        dst[size_t(y) * mw_ + x] = floatToHalf(std::clamp(src[size_t(sy) * sw + sx], 0.f, 1.f));
      }
  }
  fileLoaded_ = path;
  log(Level::Info, "depth: using fixed depth from %s (%ux%u)", path, sw, sh);
  return true;
}

void DepthProvider::transition(VkCommandBuffer cmd, Img& img) {
  if (img.initialized) return;
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcAccessMask = 0;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = img.image;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  fn_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0,
                          nullptr, 1, &b);
  img.initialized = true;
}

void DepthProvider::record(FrameContext& ctx) {
  if (!fn_ || broken_) return;
  auto& f = *fn_;
  updateSettings();
  if (off_) {  // estimated depth switched off: no requests, no output
    hasDepth_ = false;
    return;
  }
  if (ctx.color.format != VK_FORMAT_R16G16B16A16_SFLOAT) {
    if (!warnedFormat_) log(Level::Warn, "depth: colour image is not RGBA16F (format %d), skipping", int(ctx.color.format));
    warnedFormat_ = true;
    return;
  }
  if (ctx.color.extent.width != colorExt_.width || ctx.color.extent.height != colorExt_.height) {
    if (!rebuild(ctx, false)) return;
  }
  if (!xbuf_) return;
  if (fileMode_) {  // QA harness (tools/motion-eval/ss_eval.cpp): a new REFRAKT_DEPTH_FILE per frame
    const char* p = getenv("REFRAKT_DEPTH_FILE");
    if (p && *p && fileLoaded_ != p && !loadDepthFile(p)) log(Level::Error, "depth: cannot load %s", p);
  }
  if (client_.state() == DepthClient::State::Rejected) {
    if (!host_transport_) {
      log(Level::Warn, "depth: daemon rejected opaque-fd memory (status %u), falling back to shm",
          client_.lastStatus());
      if (!rebuild(ctx, true)) return;
    } else {
      log(Level::Error, "depth: daemon rejected the session (status %u), provider off", client_.lastStatus());
      broken_ = true;
      destroySized();
      return;
    }
  }

  // 0. Adaptive rate: warp statistics of a finished frame, then this frame's stats slot.
  const uint64_t rec = ring_;
  const WarpStats warpStats = readWarpStats(ctx);
  if (warpStats.valid) {
    statHoles_ += warpStats.holeFrac, statConf_ += warpStats.meanConf, statMv_ += warpStats.meanMv;
    ++statN_;
  }
  const uint32_t statSlot = uint32_t(rec % kStatRing);
  std::fill_n(statMap_ + statSlot * 4, 4, 0u);  // the GPU finished with this slot kStatRing records ago
  statWarp_[statSlot] = false;
  const ImageRef* mot = ctx.providers ? ctx.providers->image("motion") : nullptr;
  const ImageRef* mconf = ctx.providers ? ctx.providers->image("motion.2") : nullptr;
  if (mot && (mot->extent.width != colorExt_.width || mot->extent.height != colorExt_.height)) mot = nullptr;
  if (!mot || (mconf && (mconf->extent.width != colorExt_.width || mconf->extent.height != colorExt_.height)))
    mconf = nullptr;
  const bool canWarp = tf_.enabled() && mot && !fileMode_;

  // 1. Collect completions; keep only the newest ready result.
  DepthClient::Completion c;
  auto release = [&](uint32_t s) {
    slots_[s] = Slot::Free;
    f.ResetEvent(dev_, events_[s]);
  };
  while (client_.poll(c)) {
    if (c.slot >= kSlots) continue;
    if (!c.ok) {
      release(c.slot);
      ++busyReplies_;
      continue;
    }
    slotMs_[c.slot] = c.ms;
    slotFar_[c.slot] = c.farRatio;
    bool stale = false;
    for (uint32_t s = 0; s < kSlots; ++s)
      if (s != c.slot && slots_[s] == Slot::Ready) {
        if (slotId_[s] > c.id) stale = true;
        else release(s);
      }
    if (stale) release(c.slot);
    else slots_[c.slot] = Slot::Ready;
  }

  VkCommandBuffer cmd = ctx.cmd;
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                     VK_ACCESS_TRANSFER_WRITE_BIT;
  f.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0,
                       nullptr);
  transition(cmd, low_);
  transition(cmd, guide_[0]);
  transition(cmd, guide_[1]);
  transition(cmd, tfHist_[0]);
  transition(cmd, tfHist_[1]);
  transition(cmd, offImg_[0]);
  transition(cmd, offImg_[1]);
  for (auto& pair : cuOff_)
    for (Img& im : pair) transition(cmd, im);
  transition(cmd, cuLow_);
  transition(cmd, cuGuide_);
  transition(cmd, full_);
  transition(cmd, conf_);
  transition(cmd, smooth_[0]);
  transition(cmd, smooth_[1]);

  // 1b. [depth] catchup: offsets from this frame to the source frames of the requests in flight.
  if (catchup_ && !fileMode_) recordCatchupAccumulate(ctx, mot);

  // 2. Consume a ready result: copy depth + the colour it was computed from.
  bool fresh = false;
  for (uint32_t s = 0; s < kSlots; ++s) {
    if (slots_[s] != Slot::Ready) continue;
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {mw_, mh_, 1};
    r.bufferOffset = outOff_[s];
    f.CmdCopyBufferToImage(cmd, xbuf_, low_.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    r.bufferOffset = inOff_[s];
    if (warping_) {  // the warped depth + colour (this frame's previous) become the history
      tfIdx_ ^= 1u;
      guideIdx_ ^= 1u;
      warping_ = false;
    }
    guideIdx_ ^= 1u;  // keep the previous result's colour for the temporal filter
    f.CmdCopyBufferToImage(cmd, xbuf_, guide_[guideIdx_].image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    fresh = true;
    release(s);  // the daemon finished with it and the GPU set the event long ago
    noteLatency(ctx, uint32_t(ctx.frameIndex - slotId_[s]), slotMs_[s]);
    rateMsSum_ += slotMs_[s];
    statRecFresh_ = rec;
    scene_.update(slotFar_[s], ctx.providers && ctx.providers->scalar("scene_cut") > 0.5f);
    if (!hasDepth_) log(Level::Info, "depth: first result from refraktd (frame %llu)", (unsigned long long)ctx.frameIndex);
    hasDepth_ = true;
    VkMemoryBarrier tb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    tb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    tb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    f.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &tb, 0,
                         nullptr, 0, nullptr);
    // [depth] catchup: the result shows frame slotId_[s]; bring it (and its guide colour)
    // to this frame along the accumulated motion, before the temporal filter blends it
    // with the history (which is already in this frame's coordinates)
    if (catchup_ && cuFrames_[s] > 0) {
      if (cuOk_[s]) {
        recordCatchupResample(ctx, s);
        ++cuResamples_;
      } else {
        ++cuSkipped_;
      }
    }
    break;
  }

  const uint32_t ri = uint32_t(ring_++ % kRing);
  VkDescriptorImageInfo colorInfo{VK_NULL_HANDLE, ctx.color.view, VK_IMAGE_LAYOUT_GENERAL};

  // 3. Hand this frame to the daemon if a slot is free and the rate controller wants a
  // result ([depth] rate_hz: on schedule, or early when the warp gets unreliable).
  const double now = ctx.timeSeconds;
  const double dt = lastTime_ >= 0.0 ? now - lastTime_ : 0.0;
  lastTime_ = now;
  bool pending = false;
  for (uint32_t s = 0; s < kSlots; ++s) pending |= slots_[s] == Slot::InFlight;
  // [general] fps_target may lower the rate (never raise it) while the frame rate is short
  RateSettings rate = rate_;
  if (const float cap = fpsTargetDepthRateCap(); cap > 0.f && (!rate.enabled() || rate.hz > cap)) rate.hz = cap;
  if (rate.hz != rateCapLast_) {
    if (rateCapLast_ >= 0.f) rateCtl_.reset();
    rateCapLast_ = rate.hz;
  }
  const Refresh why = rateCtl_.decide(now, dt, ctx.providers && ctx.providers->scalar("scene_cut") > 0.5f, warpStats,
                                      rate, canWarp && tfValid_ && hasDepth_, pending);
  if (why != Refresh::None && (client_.state() == DepthClient::State::Connected || fileMode_)) {
    for (uint32_t s = 0; s < kSlots; ++s) {
      if (slots_[s] != Slot::Free) continue;
      VkDescriptorBufferInfo bufInfo{xbuf_, 0, VK_WHOLE_SIZE};
      VkWriteDescriptorSet w[2]{};
      for (auto& x : w) x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, x.dstSet = setsDown_[ri], x.descriptorCount = 1;
      w[0].dstBinding = 0;
      w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
      w[0].pImageInfo = &colorInfo;
      w[1].dstBinding = 1;
      w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      w[1].pBufferInfo = &bufInfo;
      f.UpdateDescriptorSets(dev_, 2, w, 0, nullptr);
      DownPC pc{int32_t(colorExt_.width), int32_t(colorExt_.height), int32_t(mw_), int32_t(mh_),
                uint32_t(inOff_[s] / 4)};
      f.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pDown_);
      f.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plDown_, 0, 1, &setsDown_[ri], 0, nullptr);
      f.CmdPushConstants(cmd, plDown_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
      f.CmdDispatch(cmd, (mw_ + 7) / 8, (mh_ + 7) / 8, 1);
      VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      hb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
      f.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0,
                           nullptr, 0, nullptr);
      f.CmdSetEvent(cmd, events_[s], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      slotId_[s] = ctx.frameIndex;
      cuFrames_[s] = 0;
      cuOk_[s] = true;
      if (fileMode_) slots_[s] = Slot::Ready;  // depth already in the slot; guide written above
      else slots_[s] = client_.submit(s, ctx.frameIndex) ? Slot::InFlight : Slot::Free;
      if (slots_[s] != Slot::Free) {
        rateCtl_.submitted(now, why, rate);
        ++rateSubmits_;
        ++rateWhy_[size_t(why)];
      }
      break;
    }
  }

  // 4. Temporal filter at model resolution, once per new result.
  if (!hasDepth_) return;
  if (!tf_.enabled()) tfValid_ = false, warping_ = false;
  else if (fresh) recordTemporalFilter(ctx, ri);
  else if (canWarp && tfValid_) recordWarp(ctx, ri, statSlot, mot, mconf);  // between results
  noteRate(ctx);

  // 5. Guided upsample of the latest depth to working resolution (every frame: the guide moves).
  const Img& lowSrc = !(tf_.enabled() && tfValid_) ? low_ : warping_ ? tfHist_[tfIdx_ ^ 1u] : tfHist_[tfIdx_];
  const Img& guideSrc = warping_ ? guide_[guideIdx_ ^ 1u] : guide_[guideIdx_];
  VkDescriptorImageInfo lowInfo{sampler_, lowSrc.view, VK_IMAGE_LAYOUT_GENERAL};
  VkDescriptorImageInfo guideInfo{sampler_, guideSrc.view, VK_IMAGE_LAYOUT_GENERAL};
  VkDescriptorImageInfo fullInfo{VK_NULL_HANDLE, full_.view, VK_IMAGE_LAYOUT_GENERAL};
  VkDescriptorImageInfo confInfo{VK_NULL_HANDLE, conf_.view, VK_IMAGE_LAYOUT_GENERAL};
  // 5a. [depth] edge_radius: near/far over a wider window at model res (layer depths of the refine)
  const uint32_t edgeRadius = refine_.enabled() ? uint32_t(refine_.radius) : 0u;
  VkDescriptorImageInfo nfInfo{sampler_, nf_.view, VK_IMAGE_LAYOUT_GENERAL};
  transition(cmd, nf_);
  if (edgeRadius) {
    VkDescriptorImageInfo nfOut{VK_NULL_HANDLE, nf_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet nw[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
      nw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      nw[i].dstSet = setsNf_[ri];
      nw[i].dstBinding = i;
      nw[i].descriptorCount = 1;
      nw[i].descriptorType = i ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      nw[i].pImageInfo = i ? &nfOut : &lowInfo;
    }
    f.UpdateDescriptorSets(dev_, 2, nw, 0, nullptr);
    NfPC npc{int32_t(mw_), int32_t(mh_), int32_t(edgeRadius), 0};
    f.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pNf_);
    f.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plNf_, 0, 1, &setsNf_[ri], 0, nullptr);
    f.CmdPushConstants(cmd, plNf_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof npc, &npc);
    f.CmdDispatch(cmd, (mw_ + 7) / 8, (mh_ + 7) / 8, 1);
    VkMemoryBarrier nb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    nb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    nb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    f.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &nb, 0,
                         nullptr, 0, nullptr);
  }
  VkWriteDescriptorSet w[6]{};
  const VkDescriptorImageInfo* infos[6] = {&colorInfo, &lowInfo, &guideInfo, &fullInfo, &confInfo, &nfInfo};
  const VkDescriptorType types[6] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                     VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
  for (uint32_t i = 0; i < 6; ++i) {
    w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[i].dstSet = setsUp_[ri];
    w[i].dstBinding = i;
    w[i].descriptorCount = 1;
    w[i].descriptorType = types[i];
    w[i].pImageInfo = infos[i];
  }
  f.UpdateDescriptorSets(dev_, 6, w, 0, nullptr);
  UpPC pc{int32_t(colorExt_.width), int32_t(colorExt_.height), int32_t(mw_), int32_t(mh_), 1.0f, 0.08f,
          refine_.strength, refine_.edgeTol, scene_.invRatio, tf_.enabled() && tfValid_ ? 1u : 0u,
          refine_.extend, edgeRadius, refine_.extendFar};
  f.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pUp_);
  f.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plUp_, 0, 1, &setsUp_[ri], 0, nullptr);
  f.CmdPushConstants(cmd, plUp_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
  f.CmdDispatch(cmd, (colorExt_.width + 7) / 8, (colorExt_.height + 7) / 8, 1);
  VkMemoryBarrier ob{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  ob.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  ob.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
  f.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (ctx.graphicsQueue ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : 0u) |
                           VK_PIPELINE_STAGE_TRANSFER_BIT,
                       0, 1, &ob, 0, nullptr, 0, nullptr);
  out_.image = full_.image;
  out_.view = full_.view;
  if (ts_.enabled()) recordTemporal(ctx, ri);
  else smoothValid_ = false;
}

// Once per ~5 s: how many frames old the depth is when it is used (end-to-end:
// downscale -> refraktd -> copy back), and the daemon's own time per frame.
void DepthProvider::noteLatency(const FrameContext& ctx, uint32_t lag, float ms) {
  lagFrames_.push_back(lag);
  daemonMs_.push_back(ms);
  if (ctx.timeSeconds - lastStatLog_ < statSecs() || lagFrames_.size() < 4) return;
  lastStatLog_ = ctx.timeSeconds;
  auto p = [](auto v, double q) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(q * double(v.size())))];
  };
  log(Level::Info, "depth: %zu results, frames behind min %u p50 %u max %u; refraktd ms min %.2f p50 %.2f; busy/failed %u; scene far/near %.1f",
      lagFrames_.size(), p(lagFrames_, 0), p(lagFrames_, 0.5), p(lagFrames_, 1.0), p(daemonMs_, 0), p(daemonMs_, 0.5),
      busyReplies_, scene_.invRatio > 0.f ? 1.f / scene_.invRatio : 0.f);
  lagFrames_.clear();
  daemonMs_.clear();
  busyReplies_ = 0;
}

void DepthProvider::updateSettings(bool force) {
  if (!cfg_) return;
  if (!cfg_->poll() && !force) return;
  const Config& c = cfg_->current();
  bool on = true;
  if (auto v = c.get("depth", "enabled")) parseBool(*v, &on);
  if (off_ == on) log(Level::Info, "depth: AI depth (estimated) %s", on ? "on" : "off ([depth] enabled = false)");
  off_ = !on;
  TemporalFilterSettings tf = parseTemporalFilterSettings(c.get("depth", "temporal"), getenv("REFRAKT_DEPTH_TEMPORAL"));
  if (force || tf.strength != tf_.strength)
    log(Level::Info, "depth: temporal filter %s (strength %.2f; [depth] temporal)", tf.enabled() ? "on" : "off",
        tf.strength);
  tf_ = tf;
  RefineSettings rf = parseRefineSettings(c.get("depth", "refine"), getenv("REFRAKT_DEPTH_REFINE"));
  rf.radius = parseEdgeRadius(c.get("depth", "edge_radius"), getenv("REFRAKT_DEPTH_EDGE_RADIUS"));
  if (const char* e = getenv("REFRAKT_DEPTH_EDGE_EXTEND"); e && *e) rf.extend = std::clamp(strtof(e, nullptr), 0.f, 8.f);  // QA
  if (const char* e = getenv("REFRAKT_DEPTH_EDGE_EXTEND_FAR"); e && *e)
    rf.extendFar = std::clamp(strtof(e, nullptr), 0.f, 8.f);
  if (force || rf.strength != refine_.strength || rf.radius != refine_.radius)
    log(Level::Info, "depth: refine (edge snapping) %s (strength %.2f; [depth] refine), near/far window radius %d "
        "model texels ([depth] edge_radius)", rf.enabled() ? "on" : "off", rf.strength, rf.radius);
  refine_ = rf;
  bool cu = true;  // [depth] catchup (REFRAKT_DEPTH_CATCHUP=0|1 overrides)
  if (auto v = c.get("depth", "catchup")) parseBool(*v, &cu);
  if (const char* e = getenv("REFRAKT_DEPTH_CATCHUP"); e && *e) cu = strcmp(e, "0") != 0;
  if (force || cu != catchup_)
    log(Level::Info, "depth: latency catch-up %s (results moved to the frame that uses them with the motion "
        "provider; [depth] catchup)", cu ? "on" : "off");
  catchup_ = cu;
  TemporalSettings n = parseTemporalSettings(c.get("depth", "smooth"), c.get("depth", "smooth_reject"),
                                             getenv("REFRAKT_DEPTH_SMOOTH"));
  if (n.histWeight != ts_.histWeight || n.reject != ts_.reject)
    log(Level::Info, "depth: temporal smoothing %s (history %.2f, reject %.3f)", n.enabled() ? "on" : "off",
        n.histWeight, n.reject);
  ts_ = n;
  RateSettings rs = parseRateSettings(c.get("depth", "rate_hz"), getenv("REFRAKT_DEPTH_RATE_HZ"),
                                      c.get("depth", "rate_holes"), c.get("depth", "rate_min_conf"),
                                      c.get("depth", "rate_fast"));
  if (force || rs.hz != rate_.hz)
    log(Level::Info, "depth: inference rate %s%.0f%s ([depth] rate_hz; warp between results, early refresh "
        "at %.0f%% holes / motion confidence < %.2f / motion > %.1f%% width per frame)",
        rs.enabled() ? "" : "every frame (", rs.hz, rs.enabled() ? " Hz" : ")", 100.0 * rs.holes, rs.minConf,
        100.0 * rs.fast);
  if (rs.hz != rate_.hz) rateCtl_.reset();
  rate_ = rs;
}

bool DepthProvider::createStatsBuffer() {
  auto& f = *fn_;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = 16;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (f.CreateBuffer(dev_, &bi, nullptr, &statDev_) != VK_SUCCESS) return false;
  VkMemoryRequirements req;
  f.GetBufferMemoryRequirements(dev_, statDev_, &req);
  int32_t td = memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (td < 0) return false;
  VkMemoryAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, uint32_t(td)};
  if (f.AllocateMemory(dev_, &dai, nullptr, &statDevMem_) != VK_SUCCESS) return false;
  if (f.BindBufferMemory(dev_, statDev_, statDevMem_, 0) != VK_SUCCESS) return false;
  bi.size = VkDeviceSize(kStatRing) * 4 * 4;
  bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if (f.CreateBuffer(dev_, &bi, nullptr, &statBuf_) != VK_SUCCESS) return false;
  f.GetBufferMemoryRequirements(dev_, statBuf_, &req);
  int32_t t = memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  if (t < 0) return false;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, uint32_t(t)};
  if (f.AllocateMemory(dev_, &ai, nullptr, &statMem_) != VK_SUCCESS) return false;
  if (f.BindBufferMemory(dev_, statBuf_, statMem_, 0) != VK_SUCCESS) return false;
  void* p = nullptr;
  if (f.MapMemory(dev_, statMem_, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) return false;
  statMap_ = static_cast<uint32_t*>(p);
  std::fill_n(statMap_, kStatRing * 4, 0u);
  statWarp_.fill(false);
  return true;
}

// Warp statistics of the newest record() whose submission has surely finished
// (more than framesInFlight records ago) and that warped after the last result.
WarpStats DepthProvider::readWarpStats(const FrameContext& ctx) {
  WarpStats st;
  const uint64_t delay = uint64_t(std::min(frameRingSize(ctx, 2), kStatRing - 1)) + 1;
  if (ring_ < delay || !statMap_) return st;
  const uint64_t r = ring_ - delay;
  const uint32_t slot = uint32_t(r % kStatRing);
  if (r <= statRecFresh_ || !statWarp_[slot]) return st;
  const uint32_t* v = statMap_ + slot * 4;
  if (v[3] == 0) return st;
  const double n = v[3];
  st.valid = true;
  st.holeFrac = float(v[0] / n);
  st.meanConf = float(v[1] / 255.0 / n);
  st.meanMv = float(v[2] / 16.0 / n / std::max(1u, colorExt_.width));
  return st;
}

// [depth] catchup: descriptor set for depth_catchup.comp (unused bindings get valid images).
VkDescriptorSet DepthProvider::writeCuSet(VkImageView motion, VkImageLayout motionLayout, uint32_t slot,
                                          VkImageView guide) {
  VkDescriptorSet set = setsCu_[cuSet_++ % kCuSets];
  const uint32_t a = cuIdx_[slot], b = a ^ 1u;
  VkDescriptorImageInfo ii[7] = {{sampler_, motion, motionLayout},
                                 {sampler_, cuOff_[slot][a].view, VK_IMAGE_LAYOUT_GENERAL},
                                 {sampler_, low_.view, VK_IMAGE_LAYOUT_GENERAL},
                                 {sampler_, guide, VK_IMAGE_LAYOUT_GENERAL},
                                 {VK_NULL_HANDLE, cuOff_[slot][b].view, VK_IMAGE_LAYOUT_GENERAL},
                                 {VK_NULL_HANDLE, cuLow_.view, VK_IMAGE_LAYOUT_GENERAL},
                                 {VK_NULL_HANDLE, cuGuide_.view, VK_IMAGE_LAYOUT_GENERAL}};
  VkWriteDescriptorSet w[7]{};
  for (uint32_t i = 0; i < 7; ++i) {
    w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[i].dstSet = set;
    w[i].dstBinding = i;
    w[i].descriptorCount = 1;
    w[i].descriptorType = i < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w[i].pImageInfo = &ii[i];
  }
  fn_->UpdateDescriptorSets(dev_, 7, w, 0, nullptr);
  return set;
}

// Every frame: for each request in flight, offset from this frame to the frame it was
// computed from (off_t(p) = mv_t(p) + off_t-1(p + mv_t(p))). A frame without motion
// (provider off / not ready) or a request older than 8 frames stops that slot's catch-up.
void DepthProvider::recordCatchupAccumulate(FrameContext& ctx, const ImageRef* mot) {
  auto& f = *fn_;
  bool any = false;
  for (uint32_t s = 0; s < kSlots; ++s) {
    if (slots_[s] == Slot::Free || slotId_[s] >= ctx.frameIndex || !cuOk_[s]) continue;
    if (!mot || cuFrames_[s] >= 8) {
      cuOk_[s] = false;
      continue;
    }
    VkDescriptorSet set = writeCuSet(mot->view, mot->layout, s, guide_[0].view);
    CuPC pc{int32_t(mw_), int32_t(mh_), int32_t(colorExt_.width), int32_t(colorExt_.height), 0u,
            cuFrames_[s] == 0 ? 1u : 0u};
    f.CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pCu_);
    f.CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plCu_, 0, 1, &set, 0, nullptr);
    f.CmdPushConstants(ctx.cmd, plCu_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    f.CmdDispatch(ctx.cmd, (mw_ + 7) / 8, (mh_ + 7) / 8, 1);
    cuIdx_[s] ^= 1u;
    ++cuFrames_[s];
    any = true;
  }
  if (!any) return;
  VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  f.CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0,
                       nullptr, 0, nullptr);
}

// A result just copied into low_ / guide_[guideIdx_]: resample both at p + offset to the
// slot's source frame (depth_catchup.comp mode 1) and copy them back in place.
void DepthProvider::recordCatchupResample(FrameContext& ctx, uint32_t s) {
  auto& f = *fn_;
  VkCommandBuffer cmd = ctx.cmd;
  VkDescriptorSet set = writeCuSet(low_.view, VK_IMAGE_LAYOUT_GENERAL, s, guide_[guideIdx_].view);
  CuPC pc{int32_t(mw_), int32_t(mh_), int32_t(colorExt_.width), int32_t(colorExt_.height), 1u, 0u};
  f.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pCu_);
  f.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plCu_, 0, 1, &set, 0, nullptr);
  f.CmdPushConstants(cmd, plCu_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
  f.CmdDispatch(cmd, (mw_ + 7) / 8, (mh_ + 7) / 8, 1);
  VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
  b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  f.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b, 0, nullptr,
                       0, nullptr);
  VkImageCopy r{};
  r.srcSubresource = r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  r.extent = {mw_, mh_, 1};
  f.CmdCopyImage(cmd, cuLow_.image, VK_IMAGE_LAYOUT_GENERAL, low_.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
  f.CmdCopyImage(cmd, cuGuide_.image, VK_IMAGE_LAYOUT_GENERAL, guide_[guideIdx_].image, VK_IMAGE_LAYOUT_GENERAL, 1,
                 &r);
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  f.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr,
                       0, nullptr);
}

// [depth] rate_hz, between results: warp the temporal filter history and the
// guide colour to this frame (depth_warp.comp), count holes / confidence / motion.
void DepthProvider::recordWarp(FrameContext& ctx, uint32_t ri, uint32_t statSlot, const ImageRef* mot,
                               const ImageRef* conf) {
  auto& f = *fn_;
  VkCommandBuffer cmd = ctx.cmd;
  // keyframe = tfHist_[tfIdx_] + guide_[guideIdx_] (unchanged while warping)
  VkDescriptorImageInfo ii[10] = {
      {sampler_, tfHist_[tfIdx_].view, VK_IMAGE_LAYOUT_GENERAL},
      {sampler_, guide_[guideIdx_].view, VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, ctx.color.view, VK_IMAGE_LAYOUT_GENERAL},
      {sampler_, mot->view, mot->layout},
      {sampler_, conf ? conf->view : mot->view, conf ? conf->layout : mot->layout},
      {VK_NULL_HANDLE, tfHist_[tfIdx_ ^ 1u].view, VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, guide_[guideIdx_ ^ 1u].view, VK_IMAGE_LAYOUT_GENERAL},
      {},
      {sampler_, offImg_[offIdx_].view, VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, offImg_[offIdx_ ^ 1u].view, VK_IMAGE_LAYOUT_GENERAL}};
  VkDescriptorBufferInfo bufInfo{statDev_, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet w[10]{};
  for (uint32_t i = 0; i < 10; ++i) {
    w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[i].dstSet = setsWarp_[ri];
    w[i].dstBinding = i;
    w[i].descriptorCount = 1;
    w[i].descriptorType = i == 7                                   ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                          : (i == 2 || i == 5 || i == 6 || i == 9) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                   : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    if (i == 7) w[i].pBufferInfo = &bufInfo;
    else w[i].pImageInfo = &ii[i];
  }
  f.UpdateDescriptorSets(dev_, 10, w, 0, nullptr);
  WarpPC pc{int32_t(mw_), int32_t(mh_), int32_t(colorExt_.width), int32_t(colorExt_.height), tf_.colorTol,
            refine_.edgeTol, conf ? 1u : 0u, 0u, warping_ ? 0u : 1u};
  {  // zero the accumulator (after the previous frame's copy out of it)
    VkMemoryBarrier tb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    tb.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    tb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    f.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &tb, 0, nullptr,
                         0, nullptr);
    f.CmdFillBuffer(cmd, statDev_, 0, 16, 0);
    tb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    tb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    f.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &tb, 0,
                         nullptr, 0, nullptr);
  }
  f.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pWarp_);
  f.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plWarp_, 0, 1, &setsWarp_[ri], 0, nullptr);
  f.CmdPushConstants(cmd, plWarp_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
  f.CmdDispatch(cmd, (mw_ + 7) / 8, (mh_ + 7) / 8, 1);
  VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
  f.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b, 0, nullptr, 0,
                       nullptr);
  VkBufferCopy bc{0, VkDeviceSize(statSlot) * 16, 16};
  f.CmdCopyBuffer(cmd, statDev_, statBuf_, 1, &bc);
  VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  hb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  f.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, nullptr, 0,
                       nullptr);
  offIdx_ ^= 1u;
  warping_ = true;
  statWarp_[statSlot] = true;
  ++rateWarps_;
}

// Once per ~5 s: inferences per second vs frames, why they were requested, and the
// refraktd GPU time they cost (the adaptive-rate saving, [depth] rate_hz).
void DepthProvider::noteRate(const FrameContext& ctx) {
  ++rateFrames_;
  const double span = ctx.timeSeconds - lastRateLog_;
  if (lastRateLog_ >= 0.0 && span < statSecs()) return;
  if (lastRateLog_ >= 0.0 && rateFrames_ > 0) {
    auto& n = rateWhy_;
    const std::string mode = rate_.enabled() ? std::to_string(int(rate_.hz)) + " Hz" : std::string("every frame");
    log(Level::Info,
        "depth: rate %s over %.2f s: %.1f fps, %.1f inferences/s (%.0f%% of frames), %u warped frames; requests "
        "every %u due %u cut %u holes %u conf %u fast %u; refraktd %.1f ms/s; warp holes %.2f%% motion conf %.2f "
        "motion %.3f%% width/frame; latency catch-up %u results (%u without motion)",
        mode.c_str(), span, rateFrames_ / span, rateSubmits_ / span, 100.0 * rateSubmits_ / rateFrames_, rateWarps_, n[1],
        n[2], n[3], n[4], n[5], n[6], rateMsSum_ / span, statN_ ? 100.0 * statHoles_ / statN_ : 0.0,
        statN_ ? statConf_ / statN_ : 1.0, statN_ ? 100.0 * statMv_ / statN_ : 0.0, cuResamples_, cuSkipped_);
  }
  lastRateLog_ = ctx.timeSeconds;
  rateFrames_ = rateSubmits_ = rateWarps_ = 0;
  cuResamples_ = cuSkipped_ = 0;
  rateWhy_.fill(0);
  rateMsSum_ = 0.0;
  statHoles_ = statConf_ = statMv_ = 0.0;
  statN_ = 0;
}

bool DepthProvider::createTfBuffer() {
  auto& f = *fn_;
  tfGroups_ = ((mw_ + 15) / 16) * ((mh_ + 15) / 16);
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = VkDeviceSize(kTfPartialBase + 8 * tfGroups_) * 4;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (f.CreateBuffer(dev_, &bi, nullptr, &tfBuf_) != VK_SUCCESS) return false;
  VkMemoryRequirements req;
  f.GetBufferMemoryRequirements(dev_, tfBuf_, &req);
  int32_t t = memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (t < 0) return false;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, uint32_t(t)};
  if (f.AllocateMemory(dev_, &ai, nullptr, &tfMem_) != VK_SUCCESS) return false;
  return f.BindBufferMemory(dev_, tfBuf_, tfMem_, 0) == VK_SUCCESS;
}

// [depth] temporal: reproject the previous filtered depth with the motion provider,
// align the new prediction to it (robust per-result affine in inverse depth), blend
// with confidence; reset on disocclusion / scene cuts. Model resolution, so the
// cost does not depend on the output size (3 small dispatches per new result).
// The first run (and every reset) writes params before anything reads them:
// tstats skips its reads on reset and tsolve writes identity + cut.
void DepthProvider::recordTemporalFilter(FrameContext& ctx, uint32_t ri) {
  auto& f = *fn_;
  VkCommandBuffer cmd = ctx.cmd;
  const ImageRef* mot = ctx.providers ? ctx.providers->image("motion") : nullptr;
  const ImageRef* conf = ctx.providers ? ctx.providers->image("motion.2") : nullptr;
  const bool cut = ctx.providers && ctx.providers->scalar("scene_cut") > 0.5f;
  if (mot && (mot->extent.width != colorExt_.width || mot->extent.height != colorExt_.height)) mot = nullptr;
  if (!mot || (conf && (conf->extent.width != colorExt_.width || conf->extent.height != colorExt_.height)))
    conf = nullptr;
  const uint32_t src = tfIdx_, dst = tfIdx_ ^ 1u;
  VkDescriptorImageInfo ii[8] = {
      {sampler_, low_.view, VK_IMAGE_LAYOUT_GENERAL},
      {sampler_, guide_[guideIdx_].view, VK_IMAGE_LAYOUT_GENERAL},
      {sampler_, tfHist_[src].view, VK_IMAGE_LAYOUT_GENERAL},
      {sampler_, guide_[guideIdx_ ^ 1u].view, VK_IMAGE_LAYOUT_GENERAL},
      {sampler_, mot ? mot->view : low_.view, mot ? mot->layout : VK_IMAGE_LAYOUT_GENERAL},
      {sampler_, conf ? conf->view : low_.view, conf ? conf->layout : VK_IMAGE_LAYOUT_GENERAL},
      {},
      {VK_NULL_HANDLE, tfHist_[dst].view, VK_IMAGE_LAYOUT_GENERAL}};
  VkDescriptorBufferInfo bufInfo{tfBuf_, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet w[8]{};
  for (uint32_t i = 0; i < 8; ++i) {
    w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[i].dstSet = setsTf_[ri];
    w[i].dstBinding = i;
    w[i].descriptorCount = 1;
    w[i].descriptorType = i == 6   ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                          : i == 7 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                   : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    if (i == 6) w[i].pBufferInfo = &bufInfo;
    else w[i].pImageInfo = &ii[i];
  }
  f.UpdateDescriptorSets(dev_, 8, w, 0, nullptr);
  TfPC pc{int32_t(mw_), int32_t(mh_), int32_t(colorExt_.width), int32_t(colorExt_.height), tf_.strength,
          tf_.colorTol, tf_.depthTol, tf_.gradTol, tf_.robust, tf_.damp, tf_.minStable, tf_.maxCount,
          mot ? 1u : 0u, conf ? 1u : 0u, (!tfValid_ || cut) ? 1u : 0u, tfGroups_};
  auto bar = [&] {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    f.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b,
                         0, nullptr, 0, nullptr);
  };
  f.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plTf_, 0, 1, &setsTf_[ri], 0, nullptr);
  f.CmdPushConstants(cmd, plTf_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
  f.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pTstats_);
  f.CmdDispatch(cmd, (mw_ + 15) / 16, (mh_ + 15) / 16, 1);
  bar();
  f.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pTsolve_);
  f.CmdDispatch(cmd, 1, 1, 1);
  bar();
  f.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pTblend_);
  f.CmdDispatch(cmd, (mw_ + 7) / 8, (mh_ + 7) / 8, 1);
  bar();
  tfIdx_ = dst;
  tfValid_ = true;
}

// EMA of the upsampled depth with motion-compensated history (motion provider
// recorded before depth by ProviderSet); output replaces out_.
void DepthProvider::recordTemporal(FrameContext& ctx, uint32_t ri) {
  auto& f = *fn_;
  VkCommandBuffer cmd = ctx.cmd;
  const ImageRef* mot = ctx.providers ? ctx.providers->image("motion") : nullptr;
  const ImageRef* conf = ctx.providers ? ctx.providers->image("motion.2") : nullptr;
  const bool cut = ctx.providers && ctx.providers->scalar("scene_cut") > 0.5f;
  if (mot && (mot->extent.width != colorExt_.width || mot->extent.height != colorExt_.height)) mot = nullptr;
  if (!mot) conf = nullptr;
  const uint32_t dst = smoothIdx_ ^ 1u, src = smoothIdx_;
  VkDescriptorImageInfo curInfo{VK_NULL_HANDLE, full_.view, VK_IMAGE_LAYOUT_GENERAL};
  VkDescriptorImageInfo histInfo{sampler_, smooth_[src].view, VK_IMAGE_LAYOUT_GENERAL};
  VkDescriptorImageInfo motInfo{sampler_, mot ? mot->view : full_.view, mot ? mot->layout : VK_IMAGE_LAYOUT_GENERAL};
  VkDescriptorImageInfo confInfo{sampler_, conf ? conf->view : full_.view,
                                 conf ? conf->layout : VK_IMAGE_LAYOUT_GENERAL};
  VkDescriptorImageInfo outInfo{VK_NULL_HANDLE, smooth_[dst].view, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo* infos[5] = {&curInfo, &histInfo, &motInfo, &confInfo, &outInfo};
  const VkDescriptorType types[5] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
  VkWriteDescriptorSet w[5]{};
  for (uint32_t i = 0; i < 5; ++i) {
    w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[i].dstSet = setsTmp_[ri];
    w[i].dstBinding = i;
    w[i].descriptorCount = 1;
    w[i].descriptorType = types[i];
    w[i].pImageInfo = infos[i];
  }
  f.UpdateDescriptorSets(dev_, 5, w, 0, nullptr);
  TmpPC pc{int32_t(colorExt_.width), int32_t(colorExt_.height), ts_.histWeight, ts_.reject, mot ? 1u : 0u,
           conf ? 1u : 0u, (!smoothValid_ || cut) ? 1u : 0u};
  f.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pTmp_);
  f.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plTmp_, 0, 1, &setsTmp_[ri], 0, nullptr);
  f.CmdPushConstants(cmd, plTmp_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
  f.CmdDispatch(cmd, (colorExt_.width + 7) / 8, (colorExt_.height + 7) / 8, 1);
  VkMemoryBarrier ob{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  ob.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  ob.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
  f.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (ctx.graphicsQueue ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : 0u) |
                           VK_PIPELINE_STAGE_TRANSFER_BIT,
                       0, 1, &ob, 0, nullptr, 0, nullptr);
  smoothIdx_ = dst;
  smoothValid_ = true;
  out_.image = smooth_[dst].image;
  out_.view = smooth_[dst].view;
}

// Static registration (link this library with link_whole so it is not dropped).
namespace {
const bool kRegistered = [] {
  registerProvider("depth", [] { return std::unique_ptr<Provider>(new DepthProvider()); });
  return true;
}();
}  // namespace

}  // namespace refrakt::depth
