// SPDX-License-Identifier: MIT-0
// ResourcePool (transient images/buffers) and ShaderCache (compute pipelines,
// on-disk VkPipelineCache under ~/.cache/refrakt, standard descriptor layout).
#pragma once

#include <refrakt/frame.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace refrakt {

struct BufferRef {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;  // non-null for host-visible buffers (persistently mapped)
};

// Camera uniform block ring entry size (>= sizeof(CameraUbo), a multiple of the
// largest minUniformBufferOffsetAlignment the spec allows, 256).
constexpr VkDeviceSize kCameraUboStride = 768;
// Packs ctx.camera into this frame's slot of the pool's host-visible camera ring
// ("core"/"camera") and sets ctx.cameraBuffer / cameraOffset. Chain::recordFrame
// calls it once per frame; GenericComputeEffect calls it when a tool records an
// effect without a chain. False (ctx untouched) when no buffer could be made.
bool publishCameraUbo(FrameContext& ctx);

class ResourcePool {
public:
    // Frames a replaced resource is kept alive before destruction.
    static constexpr uint64_t kRetireFrames = 8;

    ResourcePool(VkDevice device, VkPhysicalDevice phys, const DeviceDispatch* vk);
    ~ResourcePool();
    ResourcePool(const ResourcePool&) = delete;
    ResourcePool& operator=(const ResourcePool&) = delete;

    // Call once per frame: destroys resources retired >= kRetireFrames ago.
    void beginFrame(uint64_t frameIndex);

    // Image keyed by (owner, name, extent, format). Usage always includes
    // STORAGE|SAMPLED|TRANSFER_SRC|TRANSFER_DST (minus STORAGE if the format does
    // not support it) | extraUsage. A new image starts in UNDEFINED layout; the
    // returned ImageRef is owned by the pool and callers must keep `layout`
    // up to date. A same (owner,name) with different extent/format retires the old one.
    ImageRef* image(std::string_view owner, std::string_view name, VkExtent2D extent,
                    VkFormat format, VkImageUsageFlags extraUsage = 0);
    BufferRef* buffer(std::string_view owner, std::string_view name, VkDeviceSize size,
                      VkBufferUsageFlags usage, bool hostVisible = false);

    // 1x1 black RGBA8 image in GENERAL layout (cleared on first use with ctx.cmd).
    const ImageRef* dummy(FrameContext& ctx);

    void release(std::string_view owner);  // retire everything of an owner
    void destroyAll();                     // immediate; device must be idle

    uint32_t memoryType(uint32_t typeBits, VkMemoryPropertyFlags props) const;

private:
    struct Img {
        ImageRef ref;
        VkDeviceMemory memory = VK_NULL_HANDLE;
    };
    struct Buf {
        BufferRef ref;
    };
    struct Retired {
        uint64_t frame;
        std::vector<Img> imgs;
        std::vector<Buf> bufs;
    };
    void destroyImg(Img&);
    void destroyBuf(Buf&);

    VkDevice device_;
    VkPhysicalDevice phys_;
    const DeviceDispatch* vk_;
    VkPhysicalDeviceMemoryProperties memProps_{};
    uint64_t frame_ = 0;
    std::map<std::pair<std::string, std::string>, Img> images_;
    std::map<std::pair<std::string, std::string>, Buf> buffers_;
    std::vector<Retired> retired_;
    Img dummy_;
    bool dummyCleared_ = false;
};

// Thread-safe: every member function may be called from any thread (async
// effect builds create pipelines on worker threads, see docs/architecture.md).
class ShaderCache {
public:
    // Standard generic-effect bindings (contracts.md): 0 storage image, 1..5 samplers,
    // 6 sampler "uInput" (pre-dispatch copy of the colour for inputCopy effects),
    // 7 uniform buffer "RfxCamera" (refrakt/camera.h CameraUbo).
    static constexpr uint32_t kStandardBindings = 8;
    static constexpr uint32_t kCameraBinding = 7;
    static constexpr uint32_t kStandardPushSize = 88;  // GenericPushConstants (p[16])

    // cacheDir empty -> $XDG_CACHE_HOME/refrakt or ~/.cache/refrakt.
    ShaderCache(VkDevice device, VkPhysicalDevice phys, const DeviceDispatch* vk,
                std::string cacheDir = {});
    ~ShaderCache();  // saves the pipeline cache and destroys everything
    ShaderCache(const ShaderCache&) = delete;
    ShaderCache& operator=(const ShaderCache&) = delete;

    // Compute pipeline from SPIR-V words; deduplicated by (spirv, layout, entry,
    // specialization) hash. Owned by the cache. VK_NULL_HANDLE on failure.
    VkPipeline computePipeline(std::span<const uint32_t> spirv, VkPipelineLayout layout,
                               const char* entry = "main",
                               const VkSpecializationInfo* spec = nullptr);

    // Owned, deduplicated layouts.
    VkDescriptorSetLayout setLayout(std::span<const VkDescriptorSetLayoutBinding> bindings);
    VkPipelineLayout pipelineLayout(std::span<const VkDescriptorSetLayout> sets,
                                    uint32_t pushConstantSize);

    VkDescriptorSetLayout standardSetLayout();
    VkPipelineLayout standardPipelineLayout();
    VkSampler linearSampler();   // linear, clamp-to-edge
    VkSampler nearestSampler();  // nearest, clamp-to-edge

    bool save();  // write the pipeline cache file (atomic)
    // Pipelines were created through vkCache() by someone else (ReShade .fx
    // effects): the next save() writes the file even if no pipeline of ours changed.
    void markDirty();
    void destroy();
    VkPipelineCache vkCache() const { return cache_; }
    const std::string& cacheFile() const { return file_; }

private:
    VkDevice device_;
    const DeviceDispatch* vk_;
    std::string file_;
    VkPipelineCache cache_ = VK_NULL_HANDLE;
    std::map<uint64_t, VkPipeline> pipelines_;
    std::map<uint64_t, VkDescriptorSetLayout> setLayouts_;
    std::map<uint64_t, VkPipelineLayout> pipeLayouts_;
    VkDescriptorSetLayout stdSet_ = VK_NULL_HANDLE;
    VkPipelineLayout stdLayout_ = VK_NULL_HANDLE;
    VkSampler linear_ = VK_NULL_HANDLE, nearest_ = VK_NULL_HANDLE;
    bool dirty_ = false;
    std::recursive_mutex mu_;
};

}  // namespace refrakt
