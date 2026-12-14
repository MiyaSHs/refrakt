// SPDX-License-Identifier: MIT-0
// HDR10 (PQ / BT.2020) <-> linear scRGB conversion of the chain's RGBA16F work
// images, for the CoreDirect copy path (the compute copy path converts in the
// layer's copy shaders instead). Internal to core.
#pragma once

#include <refrakt/frame.h>

#include <memory>
#include <vector>

namespace refrakt {

class HdrPqPass {
public:
    // nullptr if the shader was not built into core or pipeline creation fails.
    static std::shared_ptr<HdrPqPass> create(FrameContext& ctx);
    ~HdrPqPass();

    // In-place conversion of `img` (RGBA16F, GENERAL, has a view). decode: PQ ->
    // linear scRGB; else linear scRGB -> PQ. `slot` (0..kSlots-1) picks one of
    // this frame's descriptor sets. Records no barriers.
    static constexpr uint32_t kSlots = 3;
    bool record(const FrameContext& ctx, const ImageRef& img, bool decode, uint32_t slot);

private:
    HdrPqPass() = default;
    VkDevice device_ = VK_NULL_HANDLE;
    const DeviceDispatch* vk_ = nullptr;
    VkPipelineLayout pl_ = VK_NULL_HANDLE;  // ShaderCache-owned
    VkPipeline pipe_ = VK_NULL_HANDLE;      // ShaderCache-owned
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets_;  // frameRingSize(ctx) * kSlots
};

}  // namespace refrakt
