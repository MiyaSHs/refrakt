// SPDX-License-Identifier: MIT-0
// Client side of the external DLSS-NR helper's shared-memory channel
// (nr_wire.h). No Vulkan. Never creates or re-initialises the channel: it
// attaches only to a mapping a running helper has set up, so a missing or
// foreign helper leaves refrakt passing frames through.
#pragma once

#include "dlss5_logic.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace refrakt::dlss5 {

class NrClient {
public:
    enum class Result { Ok, Failed, Timeout, Gone, Stopped };

    NrClient() = default;
    ~NrClient() { detach(); }
    NrClient(const NrClient&) = delete;
    NrClient& operator=(const NrClient&) = delete;

    // Map `path` if it is a regular file of ours with a valid header of the
    // supported version. Does not write anything. `why` explains a refusal.
    bool attach(const std::string& path, std::string* why = nullptr);
    void detach();
    bool attached() const { return base_ != nullptr; }

    uint32_t helperState() const;
    std::string helperReason() const;
    // Running and alive: the helper's heartbeat or answer counter moved within
    // `staleMs` (call regularly; the first call only primes it).
    bool helperAlive(uint64_t nowMs, uint64_t staleMs = 3000);
    // Another client (e.g. the dlssnr Vulkan layer in a game) bumped the
    // client heartbeat since our last exchange.
    bool otherClientActive() const;

    // Write the model settings; bumps the control sequence, and the tuning
    // sequence only when a latched field changed. Also forces the stabilizer
    // off and the SHM (non dma-buf, SDR) transport for this client.
    void applySettings(const ModelSettings& s);

    // One synchronous round trip: `proxy` (w*h RGBA8) in, `answer` (w*h RGBA8)
    // out. Polls `stop` while waiting and calls `idle` (if set) about every
    // 250 ms, so the caller's housekeeping (auto-start request file) goes on
    // during a long first answer. Worker thread only.
    Result exchange(const uint8_t* proxy, uint32_t w, uint32_t h, uint8_t* answer, int timeoutMs,
                    const std::atomic<bool>& stop, const std::function<void()>& idle = {});

    // Mark ourselves attached/detached in the status fields (cosmetic).
    void announce(bool on, uint32_t w = 0, uint32_t h = 0);

private:
    uint32_t ld(size_t off) const;
    void st(size_t off, uint32_t v);
    uint32_t add(size_t off, uint32_t v);

    uint8_t* base_ = nullptr;
    size_t size_ = 0;
    bool haveLast_ = false;
    ModelSettings last_{};
    uint32_t lastHb_ = 0, lastResp_ = 0;
    uint64_t lastMoveMs_ = 0;
    bool primed_ = false;
};

}  // namespace refrakt::dlss5
