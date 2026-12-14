// SPDX-License-Identifier: MIT-0
// Small Vulkan helpers shared by the C++ effects in shaders/effects/cpp.
#pragma once

#include <refrakt/dispatch.h>
#include <refrakt/frame.h>

#include <cstdint>
#include <span>
#include <vector>

namespace refrakt::fx {

// Default frames in flight (FrameContext::framesInFlight overrides it for rings).
inline constexpr uint32_t kFramesInFlight = 8;

// Execution + memory dependency: prior compute/transfer writes -> compute reads/writes.
void computeBarrier(const FrameContext& ctx);

// Layout transition of a whole colour image (any type). Updates nothing else.
void imageBarrier(const FrameContext& ctx, VkImage image, VkImageLayout from, VkImageLayout to,
                  VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                  VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage);

// Specialization info carrying FrameContext::workingSpace as constant 100
// (same contract as generic effects). The struct must outlive pipeline creation.
struct WorkingSpaceSpec {
    explicit WorkingSpaceSpec(const FrameContext& ctx)
        : value(static_cast<int32_t>(ctx.workingSpace)) {}
    int32_t value;
    VkSpecializationMapEntry entry{100, 0, sizeof(int32_t)};
    VkSpecializationInfo info{1, &entry, sizeof(int32_t), &value};
    WorkingSpaceSpec(const WorkingSpaceSpec&) = delete;
    WorkingSpaceSpec& operator=(const WorkingSpaceSpec&) = delete;
};

// The two-binding layout used by the C++ effects:
// binding 0 = storage image (compute), binding 1 = combined image sampler (compute).
std::vector<VkDescriptorSetLayoutBinding> storagePlusSamplerBindings();

// Ring of descriptor sets: `perFrame` sets for each of frameRingSize(ctx) frames.
class DescriptorRing {
public:
    bool create(const FrameContext& ctx, VkDescriptorSetLayout layout, uint32_t perFrame);
    void destroy();
    VkDescriptorSet get(uint64_t frameIndex, uint32_t slot) const;
    bool valid() const { return pool_ != VK_NULL_HANDLE; }
    uint32_t perFrame() const { return perFrame_; }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    const DeviceDispatch* vk_ = nullptr;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets_;
    uint32_t perFrame_ = 0;
    uint32_t frames_ = kFramesInFlight;
};

// Write binding 0 (storage, GENERAL) and binding 1 (sampled view in `sampledLayout`).
void writeStoragePlusSampler(const FrameContext& ctx, VkDescriptorSet set, VkImageView storage,
                             VkImageView sampled, VkSampler sampler, VkImageLayout sampledLayout);

}  // namespace refrakt::fx
