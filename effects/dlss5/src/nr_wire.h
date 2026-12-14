// SPDX-License-Identifier: MIT-0
// Wire layout of the external DLSS-NR helper's shared-memory channel
// (dlssnr-helper, header magic 'GNR2', version 19), as needed by refrakt's
// `dlss5` effect. Written independently from the helper's observable
// behaviour and published field order: only byte offsets of the fields refrakt
// reads or writes are listed. No code of the helper project is used here.
//
// Mapping:  [0, 64 KiB) header | [64 KiB, +F) proxy (client -> helper)
//           | [64 KiB + F, +F) answer (helper -> client) | motion (helper only)
// with F = 7680 * 4320 * 8 bytes. Every header field is a little-endian
// 32-bit atomic (except the 64-bit timestamps we never touch). Pixels are
// tightly packed RGBA8 (R first), display-referred, unless the HDR path is
// negotiated (refrakt never asks for it).
//
// Handshake: client writes the proxy + width/height, bumps seq_req (release);
// helper answers with the answer bytes, seq_ok = req (or 0 on failure),
// answeredW/H, then seq_resp = req (release).
//
// Note what the channel does NOT carry: there is no client -> helper field for
// depth or motion vectors. Motion is estimated inside the helper (NV optical
// flow on consecutive proxies); depth is zero unless a separate depth.bin
// sidecar is written next to shm.bin (docs/dlss5.md).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace refrakt::dlss5::wire {

inline constexpr uint32_t kMagic = 0x32524E47u;  // "GNR2"
inline constexpr uint32_t kVersion = 19;
inline constexpr size_t kHeaderBytes = 65536;
inline constexpr uint32_t kMaxW = 7680, kMaxH = 4320;
inline constexpr size_t kRegionBytes = size_t(kMaxW) * kMaxH * 8;
inline constexpr size_t kProxyOffset = kHeaderBytes;
inline constexpr size_t kAnswerOffset = kHeaderBytes + kRegionBytes;
// Smallest file we accept: header + proxy + answer (the helper also reserves a
// motion region after them; we never map-read it).
inline constexpr size_t kMinFileBytes = kHeaderBytes + 2 * kRegionBytes;

// Helper states (field helperState).
inline constexpr uint32_t kStateStarting = 0, kStateNoVulkan = 1, kStateNoBinaries = 2,
                          kStateModelFailed = 3, kStateRunning = 4, kStateStopped = 5;

// Byte offsets into the header.
namespace off {
inline constexpr size_t magic = 0, version = 4, seqReq = 8, seqResp = 12, width = 16, height = 20,
                        format = 24, quit = 28, heartbeat = 32, controlSeq = 36, tuningSeq = 40,
                        enabled = 44, passes = 48, unlockPasses = 52, preset = 56, style = 60,
                        autoMask = 64, intensity = 68, localTone = 72, localStructure = 76,
                        skinStructure = 80, sharpness = 84, helperState = 176, modelUp = 180,
                        layerAttached = 216, layerFramesLo = 220, layerWidth = 228,
                        layerHeight = 232, layerHeartbeat = 252, helperReasonSeq = 256,
                        helperReason = 260, gameNameSeq = 648, gameName = 652,
                        pipeline = 1860, wantMotion = 1864, mvecEnabled = 1880,
                        mvecScaleMode = 1884, mvecQuality = 1888, seqOk = 1892,
                        answeredW = 1952, answeredH = 1956, layerProxySeq = 1992,
                        layerAnswerSeq = 1996, hdrActive = 2008, hdrEncode = 2016,
                        stabilize = 2056;
inline constexpr size_t helperReasonBytes = 192, gameNameBytes = 128;
}  // namespace off

// Default channel path: $REFRAKT_DLSS5_SHM, else $DLSSNR_SHM, else
// /tmp/dlssnr-<DLSSNR_UID or uid>/shm.bin (the helper's own default; /tmp is
// what both the Wine helper (Z:\tmp) and sandboxed games can see).
std::string channelPath(const char* refraktShm, const char* dlssnrShm, const char* dlssnrUid,
                        unsigned uid);

}  // namespace refrakt::dlss5::wire
