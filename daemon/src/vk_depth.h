// SPDX-License-Identifier: MIT-0
// Vulkan compute inference backend for the Depth Anything V2 family (ViT-S/14 encoder +
// DPT head; refrakt-depth-*, depth-anything-v2-small). Cross-vendor: Vulkan 1.3 + fp16
// storage/arithmetic; VK_KHR_cooperative_matrix (fp16 16x16x16) when the device has it,
// else a plain FMA path. Weights come from the .onnx at load time (onnx_lite), no extra
// files. Frames from the layer's VK_OPAQUE_FD memory are imported straight into Vulkan:
// no CUDA anywhere. See docs/vulkan-depth.md.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "depth_math.h"

namespace refrakt::depthd {

struct VkDepthOptions {
  std::string model;      // .onnx path
  uint8_t uuid[16] = {};  // device to use (zero = first discrete GPU / first device)
  int coopmat = -1;       // -1 auto, 0 off (FMA path), 1 require
  bool acc16 = false;     // fp16 accumulators in the GEMMs (faster on GeForce, less precise)
  bool profile = false;   // per-op GPU timestamps (bench)
  bool verbose = false;
};

class VkDepth {
 public:
  VkDepth();
  ~VkDepth();
  VkDepth(const VkDepth&) = delete;
  VkDepth& operator=(const VkDepth&) = delete;

  bool init(const VkDepthOptions& o, std::string& err);
  void shutdown();
  // Frame (I/O) size; the model runs at the fixed ONNX input size, else at the frame size.
  bool prepare(uint32_t w, uint32_t h, std::string& err);
  bool sizeOk(uint32_t w, uint32_t h) const;
  const ModelShape& modelShape() const;
  uint32_t width() const;
  uint32_t height() const;
  uint32_t modelWidth() const;
  uint32_t modelHeight() const;
  const char* providerName() const;
  const std::string& deviceName() const;
  bool deviceMatches(const uint8_t uuid[16]) const;

  // Client memory (rdp VK_OPAQUE_FD): imported once per HELLO. On success the fd is owned
  // by the driver. Returns an opaque handle (nullptr + err on failure).
  void* importFd(int fd, uint64_t bufSize, uint64_t allocSize, bool dedicated, std::string& err);
  void releaseImport(void* h);

  // in: RGBA8 frame at inOff, out: half depth at outOff, both in imported memory.
  bool runImported(void* h, uint64_t inOff, uint64_t outOff, RangeTracker& rt, std::string& err);
  bool runHost(const uint8_t* rgba, uint16_t* outHalf, RangeTracker& rt, std::string& err);
  // Raw model output of the last run (mw x mh floats) for tests.
  const std::vector<float>& lastRaw() const;
  float lastFarRatio() const;
  // Bench: per-op GPU times of the last run (profile mode) as "name ms" lines.
  std::string profileReport() const;
  // GPU time of the network part of the last run (timestamps), ms; 0 when unknown.
  double lastGpuMs() const;
  // Wait for all queued work (before freeing client memory).
  void idle();

  struct Impl;

 private:
  std::unique_ptr<Impl> p_;
};

// Can this machine run the Vulkan backend at all (a Vulkan 1.3 device with fp16 storage and
// arithmetic)? Fills a short description of the chosen device. Cheap: instance + queries only.
bool vkDepthAvailable(std::string& desc);

// The same check, plus what the device would run: cooperative matrix (fp16 16x16x16 with fp32
// accumulators and 32-lane subgroups, the fast path) or the plain FMA path (slow).
struct VkDepthProbe {
  bool ok = false;
  bool coopmat = false;
  uint32_t vendorId = 0;  // PCI vendor (0x10de NVIDIA, 0x1002 AMD, 0x8086 Intel)
  std::string device;     // device name, or why nothing is usable
};
VkDepthProbe vkDepthProbe();

}  // namespace refrakt::depthd
