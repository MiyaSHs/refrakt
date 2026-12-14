// SPDX-License-Identifier: MIT-0
// refrakt NGX helper protocol ("RNX", version 1): the channel between refrakt's
// Linux side (the dlss5 effect, refrakt-nx-bench) and refrakt's own Windows NGX
// helper (refrakt-ngx-helper.exe --nr-serve, running under Wine). Plain POD,
// compiled by g++ (Linux) and clang-cl (Windows), x86-64 little endian only.
// Defined by refrakt (docs/ngx-helper.md); no other project's protocol is used.
//
// Frame Warp keeps its own lw_protocol.h (v1, unchanged): the helper still
// answers `--serve CTRL REQ DONE W H` exactly like refrakt-lw-helper.exe. See
// docs/ngx-helper.md "Convergence" for the plan to move it onto this channel.
//
// Files (all created by the Linux launcher `refrakt ngx-helper start` before
// Wine starts, in $REFRAKT_NGX_DIR, default /tmp/refrakt-<uid>/ngx, mode 0700;
// /tmp because sandboxed games (pressure-vessel) get a private XDG_RUNTIME_DIR):
//   nr.shm   header (kHeaderBytes) + regions (below), a sparse regular file
//   nr.req   FIFO client -> helper (NxMsg kRequest / kQuit)
//   nr.done  FIFO helper -> client (NxMsg kReady / kDone / kFailed)
//   nr.lock  flock()ed by the one client using the channel
// Both sides open both FIFOs read+write, so no open() ever blocks and a dead
// peer never raises SIGPIPE. A reply carries the request's seq; the client
// drops replies with any other seq (left over from a dead client).
//
// Transport of pixels ("shm", the only one the dlss5 effect uses today): the
// client writes the colour (and optional depth / motion) into the regions,
// fills NxRequest, bumps seqReq and writes kRequest. The helper copies the
// regions into its GPU images (one staging copy), runs DLSSNR, copies the
// output back into the answer region, fills NxAnswer and writes kDone.
// The helper also exports its GPU images (OPAQUE_WIN32 memory whose Unix fd
// is listed in NxHeader::slotFd, like lw_protocol.h); a client that is the
// helper's ancestor can take them with pidfd_getfd for a zero-copy path
// (flag kReqGpuSlots). Not used by the dlss5 effect yet.
#pragma once

#include <cstddef>
#include <cstdint>

namespace refrakt::nx {

inline constexpr uint32_t kMagic = 0x31584E52u;  // "RNX1"
inline constexpr uint32_t kVersion = 1;
inline constexpr size_t kHeaderBytes = 65536;
inline constexpr uint32_t kMaxW = 3840, kMaxH = 2160;

// Regions after the header, in this order, each sized for kMaxW x kMaxH.
enum Region : uint32_t { kRegColor = 0, kRegAnswer = 1, kRegDepth = 2, kRegMvec = 3, kRegions = 4 };
inline constexpr size_t kRegionBytes[kRegions] = {
    size_t(kMaxW) * kMaxH * 8,  // colour: RGBA8 or RGBA16F
    size_t(kMaxW) * kMaxH * 8,  // answer: same format as the colour
    size_t(kMaxW) * kMaxH * 4,  // depth: R32F
    size_t(kMaxW) * kMaxH * 8,  // motion vectors: RG32F, pixels (current -> previous)
};
inline constexpr size_t regionOffset(uint32_t r)
{
    size_t o = kHeaderBytes;
    for (uint32_t i = 0; i < r; ++i) o += kRegionBytes[i];
    return o;
}
inline constexpr size_t kFileBytes = regionOffset(kRegions);

// Pixel formats of the colour / answer regions.
enum ColorFormat : uint32_t {
    kRgba8 = 0,    // display-referred, sRGB-encoded 8-bit (what the dlss5 effect packs)
    kRgba16f = 1,  // half floats; not used yet
};

// Helper states (NxHeader::state).
enum State : uint32_t { kStarting = 0, kReady = 1, kFailed = 2, kStopped = 3 };

// Request flags.
inline constexpr uint32_t kReqDepth = 1u << 0;      // depth region valid
inline constexpr uint32_t kReqMvec = 1u << 1;       // motion region valid
inline constexpr uint32_t kReqReset = 1u << 2;      // drop the model's temporal history (scene cut / resize)
inline constexpr uint32_t kReqDepthInverted = 1u << 3;  // depth: 1 = near (reversed Z / inverse depth)
inline constexpr uint32_t kReqGpuSlots = 1u << 4;   // pixels already in the exported GPU slots (zero copy)
inline constexpr uint32_t kReqNoReadback = 1u << 5; // output stays in the GPU output slot

// DLSSNR settings, one-to-one with the parameter names the DLL exports
// (docs/ngx-helper.md "Parameters"). Floats are the DLL's own units.
struct NxSettings {
    uint32_t style;       // DLSSNR.Style
    uint32_t preset;      // DLSSNR.Hint.Render.Preset (0 = the DLL's default)
    uint32_t useAutoMask; // DLSSNR.UseAutoMask
    uint32_t passes;      // helper-side: evaluate N times, feeding the output back (1..5)
    float intensity;      // DLSSNR.Intensity
    float tone;           // DLSSNR.LocalToneStrength
    float structure;      // DLSSNR.LocalStructureStrength
    float skin;           // DLSSNR.SkinStructureStrength (< 0: = structure)
    uint32_t reserved[8];
};
static_assert(sizeof(NxSettings) == 64, "NxSettings layout");

struct NxRequest {
    uint32_t seq;          // = NxHeader::seqReq after the bump
    uint32_t flags;        // kReq*
    uint32_t width, height;
    uint32_t format;       // ColorFormat
    uint32_t settingsSeq;  // bump when `settings` changed
    float mvecScaleX, mvecScaleY;  // multiply the motion region by these (pixels -> the model's units)
    uint64_t frameId;      // client's frame id, echoed in the answer
    uint64_t clientNs;     // client CLOCK_MONOTONIC at the request (latency bookkeeping)
    NxSettings settings;
};
static_assert(sizeof(NxRequest) == 112, "NxRequest layout");

struct NxAnswer {
    uint32_t seq;          // request answered
    uint32_t result;       // NGX result of the (last) evaluate; 1 = success
    uint32_t width, height;
    uint64_t frameId;
    uint32_t gpuUs;        // GPU time of the evaluate(s)
    uint32_t cpuUs;        // helper wall time from reading the request to writing kDone
    uint32_t uploadUs, readbackUs;  // parts of cpuUs: region -> GPU, GPU -> answer region
    uint32_t evaluations;  // total evaluates since start
    uint32_t pad;
};
static_assert(sizeof(NxAnswer) == 48, "NxAnswer layout");

struct NxHeader {
    uint32_t magic, version;
    uint32_t headerBytes;  // kHeaderBytes
    uint32_t fileBytes;    // kFileBytes >> 12 (pages), sanity check
    int32_t helperPid;     // Wine-side pid (Windows) for logs
    uint32_t state;        // State
    uint32_t heartbeat;    // bumped by the helper about every 250 ms
    uint32_t seqReq;       // bumped by the client per request
    char status[256];      // helper's last status line (UTF-8)
    // Capabilities (helper, at kReady).
    uint32_t nrAvailable;  // DLSSNR.Available from the NGX core
    uint32_t nrFeatureId;  // NGX feature id used for DLSSNR
    uint32_t lwAvailable;  // Latewarp.Available
    uint32_t pad0;
    char nrDll[128];       // snippet file the core loaded (for logs)
    char gpu[128];
    // Exported GPU slots (see top); fd numbers inside the helper process.
    uint32_t slotW, slotH;
    int32_t slotFd[4];     // colour, depth, mvec, output; -1 = not exported
    uint64_t slotSize[4];
    uint32_t slotFormat[4];  // Vulkan VkFormat values
    uint32_t slotMemoryTypeBits[4];
    // One request / answer in flight.
    NxRequest req;
    NxAnswer ans;
};

enum MsgType : uint32_t { kMsgReady = 1, kMsgRequest = 2, kMsgDone = 3, kMsgQuit = 4, kMsgFailed = 5 };

struct NxMsg {
    uint32_t type;
    uint32_t seq;
    uint64_t frameId;
    uint32_t result;
    uint32_t pad;
};
static_assert(sizeof(NxMsg) == 24, "NxMsg layout");

}  // namespace refrakt::nx
