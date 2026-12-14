// SPDX-License-Identifier: MIT-0
// Expected FNV-1a 64 checksum of blocklist_data.h. Must be updated together
// with the list (build fails otherwise; the layer also re-verifies at runtime).
#pragma once

#include <cstdint>

namespace refrakt::blocklist {
inline constexpr uint64_t kBlocklistChecksum = 0xa6fa2416312ad9c9ull;
}  // namespace refrakt::blocklist
