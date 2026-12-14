// SPDX-License-Identifier: MIT-0
// Layer-side connection to refraktd. All socket I/O happens on a private
// thread so the render thread never blocks: it only queues requests and
// drains completions.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

#include "depthd_proto.h"

namespace refrakt::depth {

std::string depthdSocketPath();  // $REFRAKT_DEPTH_SOCKET or $XDG_RUNTIME_DIR/refrakt/depthd.sock

class DepthClient {
 public:
  enum class State { Disconnected, Connected, Rejected };

  struct Config {
    std::string socketPath;
    rdp_hello hello{};   // filled by the provider (header set by the client)
    int memfd = -1;      // owned by the client after start(); dup()ed per connection
    // Polled on the client thread: true once the GPU finished writing the input slot.
    std::function<bool(uint32_t slot)> inputReady;
    // Optional host-transport hooks, run on the client thread.
    std::function<void(uint32_t slot)> beforeSend;
    std::function<void(uint32_t slot)> afterDone;
  };

  struct Completion {
    uint32_t slot;
    uint64_t id;
    bool ok;
    float ms;
    float farRatio;  // rdp_done.far_ratio (0 = unknown / far content)
  };

  ~DepthClient() { stop(); }
  void start(Config cfg);
  void stop();

  State state() const { return state_.load(); }
  uint32_t lastStatus() const { return lastStatus_.load(); }
  std::string daemonProvider() const;

  // Render thread: queue a request (slot must not be in flight). Returns false if not connected.
  bool submit(uint32_t slot, uint64_t id);
  // Render thread: fetch one completion (ok or failed). Every submitted slot completes exactly once.
  bool poll(Completion& c);

 private:
  struct Pending {
    uint32_t slot;
    uint64_t id;
    double queuedAt;
    bool sent;
  };
  void run();
  bool connectOnce();
  void failAll();
  void complete(uint32_t slot, uint64_t id, bool ok, float ms, float farRatio = 0.f);

  Config cfg_;
  std::thread thread_;
  std::atomic<bool> stop_{false};
  std::atomic<State> state_{State::Disconnected};
  std::atomic<uint32_t> lastStatus_{0};
  int sock_ = -1;
  int wake_[2] = {-1, -1};  // pipe to wake the thread on submit/stop

  mutable std::mutex mu_;
  std::deque<Pending> pending_;  // guarded by mu_
  std::deque<Completion> done_;  // guarded by mu_
  std::string daemonProvider_;   // guarded by mu_
};

}  // namespace refrakt::depth
