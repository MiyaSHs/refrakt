// SPDX-License-Identifier: MIT-0
// Draw replay (PLANNED, API stub; nothing includes or records this yet): re-issue selected game draws,
// recorded from the game's command stream in injector mode, into refrakt-owned targets with substituted
// shaders and patched constants. Groundwork for per-object motion vectors (first consumer), sun / lamp
// shadow maps and volumetric fog in forward engines. Design adapted from Photon's dmirror
// (github.com/MiyaSHs/photon, MIT-0). Contract and open problems: docs/contracts.md "Draw replay".
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace refrakt::layer::replay {

// Identity of a draw across frames.
struct DrawKey {
  uint64_t vsHash = 0, fsHash = 0;  // engine_profile.h SpvInfo hashes of the bound stages
  VkBuffer vb = VK_NULL_HANDLE;     // first vertex buffer binding
  VkDeviceSize vbOff = 0;
  uint32_t first = 0, count = 0;    // firstIndex / indexCount (or firstVertex / vertexCount)
  bool operator==(const DrawKey&) const = default;
};

struct RecordedDraw {
  DrawKey key;
  uint32_t pass = 0;                        // main-depth pass index in the frame
  VkPipeline pipeline = VK_NULL_HANDLE;     // the game's (vertex input state reused)
  std::vector<VkBuffer> vertexBuffers;
  std::vector<VkDeviceSize> vbOffsets;
  VkBuffer indexBuffer = VK_NULL_HANDLE;
  VkDeviceSize ibOff = 0;
  VkIndexType ibType = VK_INDEX_TYPE_UINT16;
  uint32_t indexCount = 0, instanceCount = 1, firstIndex = 0;
  int32_t vertexOffset = 0;
  std::vector<uint8_t> vsConstants;         // host copy of the VS constant block (camera-scan source)
};

// Fed by the injector's draw hooks (main depth only, capped per frame).
class Recorder {
 public:
  void beginFrame();
  void onDraw(const RecordedDraw& d);
  std::span<const RecordedDraw> frame() const;
  const RecordedDraw* previous(const DrawKey& k) const;  // same object last frame

 private:
  std::vector<RecordedDraw> cur_, prev_;
};

struct ReplayPass {
  VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;  // same vertex input layout as the game's
  std::function<void(const RecordedDraw& cur, const RecordedDraw* prev, std::vector<uint8_t>& constants)> patch;
  VkImageView target = VK_NULL_HANDLE, depth = VK_NULL_HANDLE;
  VkExtent2D extent{};
};

// Re-issues `draws` with the pass's shaders / patched constants (frame end, before present).
void replay(VkCommandBuffer cmd, const ReplayPass& pass, std::span<const RecordedDraw> draws);

}  // namespace refrakt::layer::replay
