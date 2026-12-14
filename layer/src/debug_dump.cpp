// SPDX-License-Identifier: MIT-0
// Debug frame dump (see debug_dump.h). Debug-only path: allocations and file I/O are fine here.
#include "debug_dump.h"

#include "debug_dump_spv.h"

#include <refrakt/log.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifdef REFRAKT_HAVE_ZLIB
#include <zlib.h>
#endif

namespace refrakt::layer {

namespace {

float halfToFloat(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {  // subnormal
            float v = std::ldexp(static_cast<float>(m), -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 112) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

bool sampleableAsFloat(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT: case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT: case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_D24_UNORM_S8_UINT: case VK_FORMAT_D32_SFLOAT_S8_UINT:
        case VK_FORMAT_X8_D24_UNORM_PACK32: case VK_FORMAT_S8_UINT: case VK_FORMAT_UNDEFINED:
            return false;
        default:
            return true;
    }
}

// --- minimal PNG (RGB8) -----------------------------------------------------
uint32_t crc32Table(uint32_t i) {
    uint32_t c = i;
    for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xedb88320u ^ (c >> 1) : c >> 1;
    return c;
}
uint32_t crc(const uint8_t* d, size_t n, uint32_t c = 0xffffffffu) {
    static uint32_t t[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) t[i] = crc32Table(i);
        init = true;
    }
    for (size_t i = 0; i < n; ++i) c = t[(c ^ d[i]) & 0xff] ^ (c >> 8);
    return c;
}
void put32(std::vector<uint8_t>& v, uint32_t x) {
    for (int s = 24; s >= 0; s -= 8) v.push_back(static_cast<uint8_t>(x >> s));
}
void chunk(std::ofstream& o, const char* type, const std::vector<uint8_t>& data) {
    std::vector<uint8_t> b;
    put32(b, static_cast<uint32_t>(data.size()));
    b.insert(b.end(), type, type + 4);
    b.insert(b.end(), data.begin(), data.end());
    put32(b, crc(b.data() + 4, b.size() - 4) ^ 0xffffffffu);
    o.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}
std::vector<uint8_t> deflate(const std::vector<uint8_t>& raw) {
    std::vector<uint8_t> out;
#ifdef REFRAKT_HAVE_ZLIB
    uLongf n = compressBound(raw.size());
    out.resize(n);
    if (compress2(out.data(), &n, raw.data(), raw.size(), 3) == Z_OK) {
        out.resize(n);
        return out;
    }
    out.clear();
#endif
    // zlib stream of stored blocks
    out.push_back(0x78);
    out.push_back(0x01);
    size_t pos = 0;
    uint32_t a = 1, b = 0;
    for (uint8_t c : raw) {
        a = (a + c) % 65521;
        b = (b + a) % 65521;
    }
    do {
        const size_t n = std::min<size_t>(65535, raw.size() - pos);
        const bool last = pos + n == raw.size();
        out.push_back(last ? 1 : 0);
        out.push_back(n & 0xff);
        out.push_back(n >> 8);
        out.push_back(~n & 0xff);
        out.push_back((~n >> 8) & 0xff);
        out.insert(out.end(), raw.begin() + pos, raw.begin() + pos + n);
        pos += n;
    } while (pos < raw.size());
    put32(out, (b << 16) | a);
    return out;
}
bool writePng(const std::string& path, uint32_t w, uint32_t h, const std::vector<uint8_t>& rgb) {
    std::ofstream o(path, std::ios::binary);
    if (!o) return false;
    static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    o.write(reinterpret_cast<const char*>(sig), 8);
    std::vector<uint8_t> ihdr;
    put32(ihdr, w);
    put32(ihdr, h);
    ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});  // 8 bit, RGB
    chunk(o, "IHDR", ihdr);
    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(h) * (w * 3 + 1));
    for (uint32_t y = 0; y < h; ++y) {
        raw.push_back(0);
        raw.insert(raw.end(), rgb.begin() + static_cast<size_t>(y) * w * 3,
                   rgb.begin() + static_cast<size_t>(y + 1) * w * 3);
    }
    chunk(o, "IDAT", deflate(raw));
    chunk(o, "IEND", {});
    return static_cast<bool>(o);
}

bool writeNpy(const std::string& path, uint32_t w, uint32_t h, const uint16_t* data) {
    std::ofstream o(path, std::ios::binary);
    if (!o) return false;
    std::string hdr = "{'descr': '<f2', 'fortran_order': False, 'shape': (" + std::to_string(h) + ", " +
                      std::to_string(w) + ", 4), }";
    while ((10 + hdr.size() + 1) % 64) hdr += ' ';
    hdr += '\n';
    const uint16_t len = static_cast<uint16_t>(hdr.size());
    o.write("\x93NUMPY\x01\x00", 8);
    o.put(static_cast<char>(len & 0xff));
    o.put(static_cast<char>(len >> 8));
    o.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    o.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size_t(w) * h * 8));
    return static_cast<bool>(o);
}

float linearToSrgb(float x) {
    x = std::clamp(x, 0.0f, 1.0f);
    return x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1 / 2.4f) - 0.055f;
}

std::string sanitize(std::string s) {
    for (char& c : s)
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.')) c = '_';
    return s.substr(0, 64);
}

}  // namespace

std::unique_ptr<DebugDump> DebugDump::fromEnv(VkDevice dev, VkPhysicalDevice phys, const DeviceDispatch* vk) {
    const char* d = std::getenv("REFRAKT_DUMP");
    if (!d || !*d) return nullptr;
    std::unique_ptr<DebugDump> p(new DebugDump());
    p->dev_ = dev;
    p->phys_ = phys;
    p->vk_ = vk;
    p->dir_ = d;
    if (const char* e = std::getenv("REFRAKT_DUMP_EVERY")) p->every_ = std::strtoull(e, nullptr, 10);
    if (const char* e = std::getenv("REFRAKT_DUMP_MAX")) p->max_ = std::strtoull(e, nullptr, 10);
    std::error_code ec;
    std::filesystem::create_directories(p->dir_, ec);
    refrakt::log(Level::Info, "debug dump: %s every=%llu max=%llu (request file: %s/request)", d,
                 static_cast<unsigned long long>(p->every_), static_cast<unsigned long long>(p->max_), d);
    return p;
}

DebugDump::~DebugDump() {
    if (!vk_) return;
    destroyBuffer();
    if (pipe_) vk_->DestroyPipeline(dev_, pipe_, nullptr);
    if (pl_) vk_->DestroyPipelineLayout(dev_, pl_, nullptr);
    if (dsl_) vk_->DestroyDescriptorSetLayout(dev_, dsl_, nullptr);
    if (pool_) vk_->DestroyDescriptorPool(dev_, pool_, nullptr);
    if (sampler_) vk_->DestroySampler(dev_, sampler_, nullptr);
}

bool DebugDump::due(uint64_t frameIndex) {
    pending_ = false;  // finish() runs right after submit: a leftover was never submitted
    if (broken_ || count_ >= max_) return false;
    if (burstLeft_) {
        --burstLeft_;
        char n[16];
        std::snprintf(n, sizeof n, "_%03llu", static_cast<unsigned long long>(burstIdx_++));
        tag_ = burstTag_ + n;
        return true;
    }
    if (frameIndex % 10 == 0) {
        const std::string req = dir_ + "/request";
        std::ifstream f(req);
        if (f) {
            std::stringstream ss;
            ss << f.rdbuf();
            f.close();
            std::filesystem::remove(req);
            std::string req = ss.str();
            const size_t at = req.find('@');
            const uint64_t burst = at == std::string::npos ? 0 : std::strtoull(req.c_str() + at + 1, nullptr, 10);
            if (at != std::string::npos) req.resize(at);
            tag_ = sanitize(req);
            while (!tag_.empty() && tag_.back() == '_') tag_.pop_back();
            if (burst > 1) {
                burstTag_ = tag_;
                burstLeft_ = burst - 1;
                burstIdx_ = 1;
                tag_ += "_000";
            }
            return true;
        }
    }
    if (every_ && frameIndex > 0 && frameIndex % every_ == 0) {
        tag_.clear();
        return true;
    }
    return false;
}

bool DebugDump::initPipeline() {
    if (pipe_) return true;
    VkDescriptorSetLayoutBinding b[2] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dci.bindingCount = 2;
    dci.pBindings = b;
    if (vk_->CreateDescriptorSetLayout(dev_, &dci, nullptr, &dsl_) != VK_SUCCESS) return false;
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
    VkPipelineLayoutCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pci.setLayoutCount = 1;
    pci.pSetLayouts = &dsl_;
    pci.pushConstantRangeCount = 1;
    pci.pPushConstantRanges = &pcr;
    if (vk_->CreatePipelineLayout(dev_, &pci, nullptr, &pl_) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = sizeof(debug_dump_spv);
    smi.pCode = debug_dump_spv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vk_->CreateShaderModule(dev_, &smi, nullptr, &mod) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    cpi.layout = pl_;
    const VkResult r = vk_->CreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe_);
    vk_->DestroyShaderModule(dev_, mod, nullptr);
    if (r != VK_SUCCESS) return false;
    VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16},
                                  {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 16;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = ps;
    if (vk_->CreateDescriptorPool(dev_, &dpi, nullptr, &pool_) != VK_SUCCESS) return false;
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    return vk_->CreateSampler(dev_, &sci, nullptr, &sampler_) == VK_SUCCESS;
}

void DebugDump::destroyBuffer() {
    if (map_) vk_->UnmapMemory(dev_, mem_);
    if (buf_) vk_->DestroyBuffer(dev_, buf_, nullptr);
    if (mem_) vk_->FreeMemory(dev_, mem_, nullptr);
    map_ = nullptr;
    buf_ = VK_NULL_HANDLE;
    mem_ = VK_NULL_HANDLE;
    bufSize_ = 0;
}

bool DebugDump::ensureBuffer(VkDeviceSize size) {
    if (buf_ && bufSize_ >= size) return true;
    destroyBuffer();
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (vk_->CreateBuffer(dev_, &bci, nullptr, &buf_) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vk_->GetBufferMemoryRequirements(dev_, buf_, &req);
    VkPhysicalDeviceMemoryProperties mp{};
    vk_->GetPhysicalDeviceMemoryProperties(phys_, &mp);
    uint32_t type = UINT32_MAX;
    for (int pass = 0; pass < 2 && type == UINT32_MAX; ++pass)
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            const auto fl = mp.memoryTypes[i].propertyFlags;
            const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               (pass == 0 ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0);
            if ((req.memoryTypeBits & (1u << i)) && (fl & want) == want) {
                type = i;
                coherent_ = fl & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                break;
            }
        }
    if (type == UINT32_MAX) return false;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type;
    if (vk_->AllocateMemory(dev_, &mai, nullptr, &mem_) != VK_SUCCESS) return false;
    if (vk_->BindBufferMemory(dev_, buf_, mem_, 0) != VK_SUCCESS) return false;
    if (vk_->MapMemory(dev_, mem_, 0, VK_WHOLE_SIZE, 0, &map_) != VK_SUCCESS) return false;
    bufSize_ = size;
    return true;
}

bool DebugDump::record(VkCommandBuffer cmd, const std::vector<Item>& items) {
    if (!initPipeline()) {
        refrakt::log(Level::Warn, "debug dump: pipeline setup failed; dump disabled");
        broken_ = true;
        return false;
    }
    slots_.clear();
    VkDeviceSize off = 0;
    for (const auto& it : items) {
        if (!it.ref.image || !it.ref.view || !sampleableAsFloat(it.ref.format) || slots_.size() >= 16) continue;
        slots_.push_back({it.name, it.ref.extent, it.ref.format, off});
        off += (VkDeviceSize(it.ref.extent.width) * it.ref.extent.height * 8 + 255) & ~VkDeviceSize(255);
    }
    if (slots_.empty() || !ensureBuffer(off)) {
        if (!slots_.empty()) {
            refrakt::log(Level::Warn, "debug dump: cannot allocate %llu bytes; dump disabled",
                         static_cast<unsigned long long>(off));
            broken_ = true;
        }
        return false;
    }
    vk_->ResetDescriptorPool(dev_, pool_, 0);
    vk_->CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_);
    size_t si = 0;
    for (const auto& it : items) {
        if (si >= slots_.size() || slots_[si].name != it.name) continue;
        const Slot& s = slots_[si++];
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool_;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dsl_;
        VkDescriptorSet set;
        if (vk_->AllocateDescriptorSets(dev_, &ai, &set) != VK_SUCCESS) return false;
        VkImageLayout lay = it.ref.layout;
        if (lay != VK_IMAGE_LAYOUT_GENERAL && lay != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
            lay = VK_IMAGE_LAYOUT_GENERAL;
        VkDescriptorImageInfo ii{sampler_, it.ref.view, lay};
        VkDescriptorBufferInfo bi{buf_, s.offset, VkDeviceSize(s.extent.width) * s.extent.height * 8};
        VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        w[0].dstSet = w[1].dstSet = set;
        w[0].dstBinding = 0;
        w[0].descriptorCount = 1;
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[0].pImageInfo = &ii;
        w[1].dstBinding = 1;
        w[1].descriptorCount = 1;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[1].pBufferInfo = &bi;
        vk_->UpdateDescriptorSets(dev_, 2, w, 0, nullptr);
        vk_->CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_, 0, 1, &set, 0, nullptr);
        const uint32_t pc[2] = {s.extent.width, s.extent.height};
        vk_->CmdPushConstants(cmd, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
        vk_->CmdDispatch(cmd, (s.extent.width + 7) / 8, (s.extent.height + 7) / 8, 1);
    }
    VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    m.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    m.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vk_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &m, 0,
                            nullptr, 0, nullptr);
    pending_ = true;
    return true;
}

void DebugDump::finish(VkFence fence, uint64_t frameIndex, WorkingSpace space,
                       const std::vector<std::string>& chain) {
    if (!pending_) return;
    pending_ = false;
    if (vk_->WaitForFences(dev_, 1, &fence, VK_TRUE, 2'000'000'000ull) != VK_SUCCESS) {
        refrakt::log(Level::Warn, "debug dump: fence wait failed, frame %llu skipped",
                     static_cast<unsigned long long>(frameIndex));
        return;
    }
    if (!coherent_) {
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        r.memory = mem_;
        r.size = VK_WHOLE_SIZE;
        vk_->InvalidateMappedMemoryRanges(dev_, 1, &r);
    }
    char seq[32];
    std::snprintf(seq, sizeof seq, "%04llu", static_cast<unsigned long long>(count_++));
    const std::string out = dir_ + "/" + seq + (tag_.empty() ? "_f" + std::to_string(frameIndex) : "_" + tag_);
    std::error_code ec;
    std::filesystem::create_directories(out, ec);
    std::ostringstream js;
    js << "{\"frame\": " << frameIndex << ", \"working_space\": \""
       << (space == WorkingSpace::LinearScRGB ? "scrgb" : "sdr") << "\", \"chain\": [";
    for (size_t i = 0; i < chain.size(); ++i) js << (i ? ", " : "") << '"' << chain[i] << '"';
    js << "], \"images\": {";
    bool firstImg = true;
    for (const Slot& s : slots_) {
        const auto* px = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(map_) + s.offset);
        const uint32_t w = s.extent.width, h = s.extent.height;
        const bool png = s.name == "source" || s.name == "prev" || s.name == "processed" || s.name == "preui_final" || s.name == "preui_pre";
        std::string file = sanitize(s.name) + (png ? ".png" : ".npy");
        bool ok;
        if (png) {
            std::vector<uint8_t> rgb(size_t(w) * h * 3);
            size_t nonFinite = 0;
            for (size_t i = 0; i < size_t(w) * h; ++i) {
                bool bad = false;
                for (int c = 0; c < 3; ++c) {
                    float v = halfToFloat(px[i * 4 + c]);
                    if (!std::isfinite(v)) bad = true;
                    if (space == WorkingSpace::LinearScRGB) v = linearToSrgb(v * 80.0f / 203.0f);
                    rgb[i * 3 + c] = static_cast<uint8_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
                }
                if (bad) {  // NaN/Inf pixels show up magenta
                    ++nonFinite;
                    rgb[i * 3] = 255, rgb[i * 3 + 1] = 0, rgb[i * 3 + 2] = 255;
                }
            }
            if (nonFinite)
                refrakt::log(Level::Warn, "debug dump: %s has %zu NaN/Inf pixels", s.name.c_str(), nonFinite);
            ok = writePng(out + "/" + file, w, h, rgb);
        } else {
            ok = writeNpy(out + "/" + file, w, h, px);
        }
        if (!ok) refrakt::log(Level::Warn, "debug dump: cannot write %s/%s", out.c_str(), file.c_str());
        js << (firstImg ? "" : ", ") << '"' << s.name << "\": {\"file\": \"" << file << "\", \"w\": " << w
           << ", \"h\": " << h << ", \"format\": " << static_cast<int>(s.format) << "}";
        firstImg = false;
    }
    js << "}}\n";
    std::ofstream(out + "/info.json") << js.str();
    refrakt::log(Level::Info, "debug dump: wrote %s", out.c_str());
}

}  // namespace refrakt::layer
