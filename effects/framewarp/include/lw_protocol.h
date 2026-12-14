// SPDX-License-Identifier: MIT-0
// Shared control block between refrakt's Linux side (layer / bench) and the Wine
// Frame Warp helper (refrakt-lw-helper.exe --serve). Plain POD, compiled by g++
// (Linux) and clang-cl (Windows), x86-64 only.
//
// Setup (docs/framewarp.md "Vulkan route"):
//  1. Linux side creates CTRL (a file in $XDG_RUNTIME_DIR, LwControl sized) and two
//     FIFOs REQ and DONE, opens both FIFOs O_RDWR (never blocks), then starts the
//     helper as its own child: wine refrakt-lw-helper.exe --serve CTRL REQ DONE W H.
//  2. Helper maps CTRL, creates its Vulkan device, NGX and the latewarp feature, and
//     allocates exportable images (OPAQUE_WIN32). winevulkan keeps the host opaque fd
//     of each in a wineserver D3DKMT object; the helper takes it into its own fd table
//     and stores the numbers in LwControl::fd, then writes one LwMsg{kReady} to DONE.
//  3. Linux side (the helper's ancestor) takes each fd with pidfd_getfd and imports it
//     as VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT with the same image parameters.
// Per frame:
//  - Linux side copies the HUD-less colour (and depth, UI) into the shared images,
//    waits for that copy (fence), writes the cameras into LwControl::cam, writes
//    LwMsg{kWarp, frame} to REQ.
//  - Helper records + submits the NGX evaluate (output into the shared output image),
//    waits for it, writes LwMsg{kDone, frame, result, gpu_us} to DONE.
//  - Linux side reads DONE and presents the output (copy / composite).
// Semaphores cannot be shared this way (Wine's D3DKMT sync objects hand out no fd), so
// the sync is CPU-side: fence waits + FIFO wake-ups.
#pragma once

#include <cstdint>

namespace refrakt::lw {

inline constexpr uint32_t kMagic = 0x3257574Cu;  // "LWW2"
inline constexpr uint32_t kVersion = 1;

enum Slot : uint32_t { kHudless = 0, kDepth = 1, kOutput = 2, kUi = 3, kBackbuffer = 4, kSlots = 5 };

// Image formats of the slots (Vulkan enum values, so the Windows side needs no Linux headers).
inline constexpr uint32_t kFormatRgba8 = 37;  // VK_FORMAT_R8G8B8A8_UNORM
inline constexpr uint32_t kFormatR32f = 100;  // VK_FORMAT_R32_SFLOAT
// Usage of every shared image: SAMPLED | STORAGE | TRANSFER_SRC | TRANSFER_DST.
inline constexpr uint32_t kUsage = 0x4 | 0x8 | 0x1 | 0x2;

struct LwCamera {
  float worldToView[16];         // target camera (latest input), row vectors
  float viewToClip[16];
  float renderedWorldToView[16];  // camera the frame was rendered with
  float renderedViewToClip[16];
};

struct LwControl {
  uint32_t magic, version;
  uint32_t width, height;
  uint32_t depthInverted;
  uint32_t useHud;               // UI + backbuffer slots are used
  int32_t helperPid;             // Windows-side info only
  uint32_t ready;                // 1 = fds below valid, 2 = helper failed (see status)
  int32_t fd[kSlots];            // fd numbers in the helper process
  uint64_t size[kSlots];         // allocation sizes
  uint32_t format[kSlots];
  uint32_t memoryTypeBits[kSlots];
  LwCamera cam;                  // written by the Linux side before each kWarp
  uint64_t frameId;
  char status[256];              // helper's last status line
};

enum MsgType : uint32_t { kReady = 1, kWarp = 2, kDone = 3, kQuit = 4, kFailed = 5 };

struct LwMsg {
  uint32_t type;
  uint32_t result;   // NGX result for kDone
  uint64_t frame;
  uint32_t gpuUs;    // helper-measured GPU time of the evaluate, microseconds
  uint32_t cpuUs;    // helper-side time from reading kWarp to writing kDone
};
static_assert(sizeof(LwMsg) == 24, "LwMsg layout");

}  // namespace refrakt::lw
