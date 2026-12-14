// SPDX-License-Identifier: MIT-0
#include "blockguard.h"

#include <refrakt/log.h>

#include "blocklist.h"

#include <mutex>

namespace refrakt::layer::blockguard {

std::atomic<bool> g_blocked{true};

namespace {
std::once_flag g_once;

void evaluateOnce() {
  namespace bl = refrakt::blocklist;
  std::string why;
  if (!bl::integrityOk(&why)) {
    // tampered list: refuse to process anything, in every mode
    refrakt::log(refrakt::Level::Error, "refrakt layer: %s; passthrough for this process", why.c_str());
    g_blocked.store(true);
    return;
  }
  // Post mode host (the layer inside gamescope) is never blocked.
  if (bl::isCompositorProcess()) {
    g_blocked.store(false);
    return;
  }
  bl::Verdict v = bl::evaluate(bl::gatherProcess());
  if (v.blocked)
    refrakt::log(refrakt::Level::Warn, "refrakt layer: injection blocked (%s); passthrough for this process",
                 v.reason.c_str());
  g_blocked.store(v.blocked);
}
}  // namespace

bool atInstance() {
  std::call_once(g_once, evaluateOnce);
  return g_blocked.load();
}
bool atDevice() {
  std::call_once(g_once, evaluateOnce);
  return g_blocked.load();
}
bool atSwapchain() {
  std::call_once(g_once, evaluateOnce);
  return g_blocked.load();
}

}  // namespace refrakt::layer::blockguard
