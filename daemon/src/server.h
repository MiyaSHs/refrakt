// SPDX-License-Identifier: MIT-0
#pragma once
#include <string>

#include "engine.h"

namespace refrakt::depthd {

std::string defaultSocketPath();

// Runs the unix SOCK_SEQPACKET server until SIGINT/SIGTERM. Returns exit code.
int runServer(Engine& engine, const std::string& socketPath, uint32_t defaultW, uint32_t defaultH,
              bool verbose);

}  // namespace refrakt::depthd
