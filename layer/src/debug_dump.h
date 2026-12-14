// SPDX-License-Identifier: MIT-0
// Debug frame dump (post/compute path only), for visual QA:
//   REFRAKT_DUMP=dir            enable; nothing is created or recorded without it
//   REFRAKT_DUMP_EVERY=N        dump every N processed frames (default 0 = only on request)
//   REFRAKT_DUMP_MAX=N          stop after N dumps (default 50)
//   REFRAKT_DUMP_ITEMS=a,b      only these items (source, prev, processed, motion, depth, ...)
//   dir/request                 one-shot: its content (a tag, may be empty) names the next dump;
//                               the layer deletes it (checked every 10 frames). "tag@N" dumps the
//                               next N consecutive frames as tag_000 .. tag_N-1 (temporal QA)
// Each dump writes dir/<seq>_<tag>/: source.png (unmodified input), prev.png (previous
// input), processed.png (chain output), <provider>.npy (raw float16 HxWx4 of every live
// provider image, e.g. motion.npy, motion.2.npy, depth.npy, hud_mask.npy) and info.json.
// The frame is read back synchronously (fence wait + PNG encode): a visible hitch per dump.
#pragma once

#include <refrakt/dispatch.h>
#include <refrakt/frame.h>

#include <vulkan/vulkan.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace refrakt::layer {

class DebugDump {
public:
    struct Item {
        std::string name;  // "source", "prev", "processed" -> PNG; anything else -> NPY
        ImageRef ref;
    };

    // nullptr unless REFRAKT_DUMP is set.
    static std::unique_ptr<DebugDump> fromEnv(VkDevice dev, VkPhysicalDevice phys, const DeviceDispatch* vk);
    ~DebugDump();

    // True if this frame should be dumped (consumes a pending request).
    bool due(uint64_t frameIndex);
    // Records readback dispatches; images must be readable by compute shaders (prior
    // writes made visible by the caller). Returns false if nothing was recorded.
    bool record(VkCommandBuffer cmd, const std::vector<Item>& items);
    bool pending() const { return pending_; }
    void cancel() { pending_ = false; }  // recorded but not submitted
    // Waits for `fence` (the submission containing record()) and writes the files.
    void finish(VkFence fence, uint64_t frameIndex, WorkingSpace space, const std::vector<std::string>& chain);

private:
    DebugDump() = default;
    bool initPipeline();
    bool ensureBuffer(VkDeviceSize size);
    void destroyBuffer();

    VkDevice dev_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    const DeviceDispatch* vk_ = nullptr;
    std::string dir_;
    uint64_t every_ = 0, max_ = 50, count_ = 0;
    std::string tag_;
    std::string burstTag_;  // "tag@N" request: N consecutive dumps
    uint64_t burstLeft_ = 0, burstIdx_ = 0;
    bool pending_ = false, broken_ = false;

    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout pl_ = VK_NULL_HANDLE;
    VkPipeline pipe_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkBuffer buf_ = VK_NULL_HANDLE;
    VkDeviceMemory mem_ = VK_NULL_HANDLE;
    VkDeviceSize bufSize_ = 0;
    bool coherent_ = true;
    void* map_ = nullptr;

    struct Slot {
        std::string name;
        VkExtent2D extent;
        VkFormat format;
        VkDeviceSize offset;
    };
    std::vector<Slot> slots_;
};

}  // namespace refrakt::layer
