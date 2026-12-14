// SPDX-License-Identifier: MIT-0
// ResourcePool + ShaderCache.
#include <refrakt/camera.h>
#include <refrakt/dispatch.h>
#include <refrakt/log.h>
#include <refrakt/resources.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include <sys/stat.h>
#include <unistd.h>

namespace refrakt {
namespace {

uint64_t fnv(const void* data, size_t n, uint64_t h = 0xcbf29ce484222325ull)
{
    auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}
template <class T>
uint64_t fnvv(const T& v, uint64_t h) { return fnv(&v, sizeof v, h); }

void mkdirs(const std::string& dir)
{
    std::string cur;
    for (size_t i = 0; i < dir.size(); ++i) {
        cur += dir[i];
        if ((dir[i] == '/' && i > 0) || i + 1 == dir.size()) ::mkdir(cur.c_str(), 0755);
    }
}

}  // namespace

// ---- ResourcePool ------------------------------------------------------------

ResourcePool::ResourcePool(VkDevice device, VkPhysicalDevice phys, const DeviceDispatch* vk)
    : device_(device), phys_(phys), vk_(vk)
{
    if (vk_ && vk_->GetPhysicalDeviceMemoryProperties) vk_->GetPhysicalDeviceMemoryProperties(phys_, &memProps_);
}

ResourcePool::~ResourcePool() { destroyAll(); }

uint32_t ResourcePool::memoryType(uint32_t typeBits, VkMemoryPropertyFlags props) const
{
    for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i)
        if ((typeBits & (1u << i)) && (memProps_.memoryTypes[i].propertyFlags & props) == props) return i;
    return UINT32_MAX;
}

void ResourcePool::destroyImg(Img& i)
{
    if (i.ref.view) vk_->DestroyImageView(device_, i.ref.view, nullptr);
    if (i.ref.image) vk_->DestroyImage(device_, i.ref.image, nullptr);
    if (i.memory) vk_->FreeMemory(device_, i.memory, nullptr);
    i = Img{};
}

void ResourcePool::destroyBuf(Buf& b)
{
    if (b.ref.mapped) vk_->UnmapMemory(device_, b.ref.memory);
    if (b.ref.buffer) vk_->DestroyBuffer(device_, b.ref.buffer, nullptr);
    if (b.ref.memory) vk_->FreeMemory(device_, b.ref.memory, nullptr);
    b = Buf{};
}

void ResourcePool::beginFrame(uint64_t frameIndex)
{
    frame_ = frameIndex;
    for (auto it = retired_.begin(); it != retired_.end();) {
        if (frameIndex >= it->frame + kRetireFrames) {
            for (auto& i : it->imgs) destroyImg(i);
            for (auto& b : it->bufs) destroyBuf(b);
            it = retired_.erase(it);
        } else {
            ++it;
        }
    }
}

ImageRef* ResourcePool::image(std::string_view owner, std::string_view name, VkExtent2D extent,
                              VkFormat format, VkImageUsageFlags extraUsage)
{
    auto key = std::make_pair(std::string(owner), std::string(name));
    if (auto it = images_.find(key); it != images_.end()) {
        auto& r = it->second.ref;
        if (r.extent.width == extent.width && r.extent.height == extent.height && r.format == format)
            return &r;
        retired_.push_back({frame_, {it->second}, {}});
        images_.erase(it);
    }
    if (!extent.width || !extent.height) return nullptr;

    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT | extraUsage;
    if (vk_->GetPhysicalDeviceFormatProperties) {
        VkFormatProperties fp{};
        vk_->GetPhysicalDeviceFormatProperties(phys_, format, &fp);
        if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    } else {
        usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    }

    Img img;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.extent = {extent.width, extent.height, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vk_->CreateImage(device_, &ci, nullptr, &img.ref.image) != VK_SUCCESS) {
        log(Level::Error, "pool: vkCreateImage %s/%s %ux%u failed", key.first.c_str(), key.second.c_str(),
            extent.width, extent.height);
        return nullptr;
    }
    VkMemoryRequirements req;
    vk_->GetImageMemoryRequirements(device_, img.ref.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX) ai.memoryTypeIndex = memoryType(req.memoryTypeBits, 0);
    if (ai.memoryTypeIndex == UINT32_MAX || vk_->AllocateMemory(device_, &ai, nullptr, &img.memory) != VK_SUCCESS ||
        vk_->BindImageMemory(device_, img.ref.image, img.memory, 0) != VK_SUCCESS) {
        log(Level::Error, "pool: image memory for %s/%s failed", key.first.c_str(), key.second.c_str());
        destroyImg(img);
        return nullptr;
    }
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img.ref.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vk_->CreateImageView(device_, &vi, nullptr, &img.ref.view) != VK_SUCCESS) {
        destroyImg(img);
        return nullptr;
    }
    img.ref.format = format;
    img.ref.extent = extent;
    img.ref.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    auto [it, _] = images_.emplace(key, img);
    return &it->second.ref;
}

BufferRef* ResourcePool::buffer(std::string_view owner, std::string_view name, VkDeviceSize size,
                                VkBufferUsageFlags usage, bool hostVisible)
{
    auto key = std::make_pair(std::string(owner), std::string(name));
    if (auto it = buffers_.find(key); it != buffers_.end()) {
        if (it->second.ref.size == size) return &it->second.ref;
        retired_.push_back({frame_, {}, {it->second}});
        buffers_.erase(it);
    }
    if (!size) return nullptr;
    Buf b;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = size;
    ci.usage = usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vk_->CreateBuffer(device_, &ci, nullptr, &b.ref.buffer) != VK_SUCCESS) return nullptr;
    VkMemoryRequirements req;
    vk_->GetBufferMemoryRequirements(device_, b.ref.buffer, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    VkMemoryPropertyFlags props = hostVisible
        ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    ai.memoryTypeIndex = memoryType(req.memoryTypeBits, props);
    if (ai.memoryTypeIndex == UINT32_MAX && !hostVisible) ai.memoryTypeIndex = memoryType(req.memoryTypeBits, 0);
    if (ai.memoryTypeIndex == UINT32_MAX || vk_->AllocateMemory(device_, &ai, nullptr, &b.ref.memory) != VK_SUCCESS ||
        vk_->BindBufferMemory(device_, b.ref.buffer, b.ref.memory, 0) != VK_SUCCESS) {
        destroyBuf(b);
        return nullptr;
    }
    if (hostVisible && vk_->MapMemory(device_, b.ref.memory, 0, VK_WHOLE_SIZE, 0, &b.ref.mapped) != VK_SUCCESS) {
        destroyBuf(b);
        return nullptr;
    }
    b.ref.size = size;
    auto [it, _] = buffers_.emplace(key, b);
    return &it->second.ref;
}

const ImageRef* ResourcePool::dummy(FrameContext& ctx)
{
    if (!dummy_.ref.image) {
        ImageRef* r = image("core", "dummy", {1, 1}, VK_FORMAT_R8G8B8A8_UNORM);
        if (!r) return nullptr;
        // move ownership out of the keyed map so release("core") can't drop it
        auto it = images_.find({"core", "dummy"});
        dummy_ = it->second;
        images_.erase(it);
        dummyCleared_ = false;
    }
    if (!dummyCleared_ && ctx.cmd) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = 0;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = dummy_.ref.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vk_->CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                nullptr, 0, nullptr, 1, &b);
        VkClearColorValue black{};
        vk_->CmdClearColorImage(ctx.cmd, dummy_.ref.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1,
                                &b.subresourceRange);
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        vk_->CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                                nullptr, 0, nullptr, 1, &b);
        dummy_.ref.layout = VK_IMAGE_LAYOUT_GENERAL;
        dummyCleared_ = true;
    }
    return &dummy_.ref;
}

void ResourcePool::release(std::string_view owner)
{
    Retired r{frame_, {}, {}};
    for (auto it = images_.begin(); it != images_.end();) {
        if (it->first.first == owner) { r.imgs.push_back(it->second); it = images_.erase(it); }
        else ++it;
    }
    for (auto it = buffers_.begin(); it != buffers_.end();) {
        if (it->first.first == owner) { r.bufs.push_back(it->second); it = buffers_.erase(it); }
        else ++it;
    }
    if (!r.imgs.empty() || !r.bufs.empty()) retired_.push_back(std::move(r));
}

void ResourcePool::destroyAll()
{
    if (!vk_) return;
    for (auto& [k, i] : images_) destroyImg(i);
    for (auto& [k, b] : buffers_) destroyBuf(b);
    images_.clear();
    buffers_.clear();
    for (auto& r : retired_) {
        for (auto& i : r.imgs) destroyImg(i);
        for (auto& b : r.bufs) destroyBuf(b);
    }
    retired_.clear();
    if (dummy_.ref.image) destroyImg(dummy_);
    dummyCleared_ = false;
}

// ---- ShaderCache ---------------------------------------------------------------

ShaderCache::ShaderCache(VkDevice device, VkPhysicalDevice phys, const DeviceDispatch* vk, std::string cacheDir)
    : device_(device), vk_(vk)
{
    if (cacheDir.empty()) {
        if (const char* x = std::getenv("XDG_CACHE_HOME"); x && x[0]) cacheDir = std::string(x) + "/refrakt";
        else if (const char* h = std::getenv("HOME"); h && h[0]) cacheDir = std::string(h) + "/.cache/refrakt";
        else cacheDir = "/tmp/refrakt-cache-" + std::to_string(::getuid());
    }
    VkPhysicalDeviceProperties props{};
    if (vk_->GetPhysicalDeviceProperties) vk_->GetPhysicalDeviceProperties(phys, &props);
    char name[128];
    std::snprintf(name, sizeof name, "/pipelines-%04x-%04x-%08x.bin", props.vendorID, props.deviceID,
                  props.driverVersion);
    mkdirs(cacheDir);
    file_ = cacheDir + name;

    std::string data;
    if (std::ifstream f(file_, std::ios::binary); f) {
        std::stringstream ss;
        ss << f.rdbuf();
        data = ss.str();
    }
    // Header: u32 length, u32 version, u32 vendor, u32 device, u8 uuid[16].
    bool valid = data.size() >= 32;
    if (valid) {
        uint32_t hdr[4];
        std::memcpy(hdr, data.data(), 16);
        valid = hdr[1] == VK_PIPELINE_CACHE_HEADER_VERSION_ONE && hdr[2] == props.vendorID &&
                hdr[3] == props.deviceID && !std::memcmp(data.data() + 16, props.pipelineCacheUUID, VK_UUID_SIZE);
    }
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    if (valid) {
        ci.initialDataSize = data.size();
        ci.pInitialData = data.data();
    }
    if (vk_->CreatePipelineCache(device_, &ci, nullptr, &cache_) != VK_SUCCESS) {
        ci.initialDataSize = 0;
        ci.pInitialData = nullptr;
        if (vk_->CreatePipelineCache(device_, &ci, nullptr, &cache_) != VK_SUCCESS) cache_ = VK_NULL_HANDLE;
    }
    log(Level::Debug, "shader cache: %s (%s)", file_.c_str(), valid ? "loaded" : "new");
}

ShaderCache::~ShaderCache() { destroy(); }

VkPipeline ShaderCache::computePipeline(std::span<const uint32_t> spirv, VkPipelineLayout layout,
                                        const char* entry, const VkSpecializationInfo* spec)
{
    std::lock_guard lk(mu_);
    if (spirv.empty() || !layout) return VK_NULL_HANDLE;
    uint64_t h = fnv(spirv.data(), spirv.size_bytes());
    h = fnvv(layout, h);
    h = fnv(entry, std::strlen(entry), h);
    if (spec) {
        if (spec->mapEntryCount) h = fnv(spec->pMapEntries, spec->mapEntryCount * sizeof(VkSpecializationMapEntry), h);
        if (spec->dataSize) h = fnv(spec->pData, spec->dataSize, h);
    }
    if (auto it = pipelines_.find(h); it != pipelines_.end()) return it->second;

    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = spirv.size_bytes();
    mi.pCode = spirv.data();
    VkShaderModule mod;
    if (vk_->CreateShaderModule(device_, &mi, nullptr, &mod) != VK_SUCCESS) {
        log(Level::Error, "shader cache: vkCreateShaderModule failed");
        return VK_NULL_HANDLE;
    }
    VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pi.stage.module = mod;
    pi.stage.pName = entry;
    pi.stage.pSpecializationInfo = spec;
    pi.layout = layout;
    VkPipeline p = VK_NULL_HANDLE;
    VkResult r = vk_->CreateComputePipelines(device_, cache_, 1, &pi, nullptr, &p);
    vk_->DestroyShaderModule(device_, mod, nullptr);
    if (r != VK_SUCCESS) {
        log(Level::Error, "shader cache: vkCreateComputePipelines failed (%d)", r);
        return VK_NULL_HANDLE;
    }
    pipelines_[h] = p;
    dirty_ = true;
    return p;
}

VkDescriptorSetLayout ShaderCache::setLayout(std::span<const VkDescriptorSetLayoutBinding> bindings)
{
    std::lock_guard lk(mu_);
    uint64_t h = 0xcbf29ce484222325ull;
    for (const auto& b : bindings) {
        h = fnvv(b.binding, h);
        h = fnvv(b.descriptorType, h);
        h = fnvv(b.descriptorCount, h);
        h = fnvv(b.stageFlags, h);
    }
    if (auto it = setLayouts_.find(h); it != setLayouts_.end()) return it->second;
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.bindingCount = static_cast<uint32_t>(bindings.size());
    ci.pBindings = bindings.data();
    VkDescriptorSetLayout l;
    if (vk_->CreateDescriptorSetLayout(device_, &ci, nullptr, &l) != VK_SUCCESS) return VK_NULL_HANDLE;
    setLayouts_[h] = l;
    return l;
}

VkPipelineLayout ShaderCache::pipelineLayout(std::span<const VkDescriptorSetLayout> sets, uint32_t pushSize)
{
    std::lock_guard lk(mu_);
    uint64_t h = fnv(sets.data(), sets.size_bytes());
    h = fnvv(pushSize, h);
    if (auto it = pipeLayouts_.find(h); it != pipeLayouts_.end()) return it->second;
    VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize};
    VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    ci.setLayoutCount = static_cast<uint32_t>(sets.size());
    ci.pSetLayouts = sets.data();
    ci.pushConstantRangeCount = pushSize ? 1 : 0;
    ci.pPushConstantRanges = &pc;
    VkPipelineLayout l;
    if (vk_->CreatePipelineLayout(device_, &ci, nullptr, &l) != VK_SUCCESS) return VK_NULL_HANDLE;
    pipeLayouts_[h] = l;
    return l;
}

VkDescriptorSetLayout ShaderCache::standardSetLayout()
{
    std::lock_guard lk(mu_);
    if (stdSet_) return stdSet_;
    VkDescriptorSetLayoutBinding b[kStandardBindings]{};
    for (uint32_t i = 0; i < kStandardBindings; ++i) {
        b[i].binding = i;
        b[i].descriptorType = i == 0                ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                              : i == kCameraBinding ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                                    : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    stdSet_ = setLayout(b);
    return stdSet_;
}

VkPipelineLayout ShaderCache::standardPipelineLayout()
{
    std::lock_guard lk(mu_);
    if (stdLayout_) return stdLayout_;
    VkDescriptorSetLayout s = standardSetLayout();
    if (!s) return VK_NULL_HANDLE;
    stdLayout_ = pipelineLayout(std::span(&s, 1), kStandardPushSize);
    return stdLayout_;
}

static VkSampler makeSampler(VkDevice d, const DeviceDispatch* vk, VkFilter f)
{
    VkSamplerCreateInfo ci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    ci.magFilter = ci.minFilter = f;
    ci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    ci.addressModeU = ci.addressModeV = ci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    ci.maxLod = 0.f;
    VkSampler s = VK_NULL_HANDLE;
    vk->CreateSampler(d, &ci, nullptr, &s);
    return s;
}

VkSampler ShaderCache::linearSampler()
{
    std::lock_guard lk(mu_);
    if (!linear_) linear_ = makeSampler(device_, vk_, VK_FILTER_LINEAR);
    return linear_;
}

VkSampler ShaderCache::nearestSampler()
{
    std::lock_guard lk(mu_);
    if (!nearest_) nearest_ = makeSampler(device_, vk_, VK_FILTER_NEAREST);
    return nearest_;
}

void ShaderCache::markDirty()
{
    std::lock_guard lk(mu_);
    dirty_ = true;
}

bool ShaderCache::save()
{
    std::lock_guard lk(mu_);
    if (!cache_ || !dirty_ || !vk_->GetPipelineCacheData) return false;
    size_t size = 0;
    if (vk_->GetPipelineCacheData(device_, cache_, &size, nullptr) != VK_SUCCESS || !size) return false;
    std::string data(size, '\0');
    if (vk_->GetPipelineCacheData(device_, cache_, &size, data.data()) != VK_SUCCESS) return false;
    data.resize(size);
    std::string tmp = file_ + ".tmp." + std::to_string(::getpid());
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write(data.data(), static_cast<std::streamsize>(data.size()));
        if (!f) return false;
    }
    if (std::rename(tmp.c_str(), file_.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    dirty_ = false;
    return true;
}

void ShaderCache::destroy()
{
    std::lock_guard lk(mu_);
    if (!vk_ || !device_) return;
    save();
    for (auto& [h, p] : pipelines_) vk_->DestroyPipeline(device_, p, nullptr);
    for (auto& [h, l] : pipeLayouts_) vk_->DestroyPipelineLayout(device_, l, nullptr);
    for (auto& [h, l] : setLayouts_) vk_->DestroyDescriptorSetLayout(device_, l, nullptr);
    pipelines_.clear();
    pipeLayouts_.clear();
    setLayouts_.clear();
    stdSet_ = VK_NULL_HANDLE;
    stdLayout_ = VK_NULL_HANDLE;
    if (linear_) vk_->DestroySampler(device_, linear_, nullptr);
    if (nearest_) vk_->DestroySampler(device_, nearest_, nullptr);
    linear_ = nearest_ = VK_NULL_HANDLE;
    if (cache_) vk_->DestroyPipelineCache(device_, cache_, nullptr);
    cache_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
}

bool publishCameraUbo(FrameContext& ctx)
{
    if (!ctx.pool) return false;
    const uint32_t ring = frameRingSize(ctx);
    BufferRef* b = ctx.pool->buffer("core", "camera", VkDeviceSize(ring) * kCameraUboStride,
                                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
    if (!b || !b->mapped) return false;
    const VkDeviceSize off = VkDeviceSize(ctx.frameIndex % ring) * kCameraUboStride;
    const CameraUbo u = packCameraUbo(ctx.camera, ctx.frameIndex, ctx.jitter);
    std::memcpy(static_cast<char*>(b->mapped) + off, &u, sizeof u);
    ctx.cameraBuffer = b->buffer;
    ctx.cameraOffset = off;
    return true;
}

}  // namespace refrakt
