// SPDX-License-Identifier: MIT-0
// Pure logic (no Qt) for the panel's injector-mode box: interprets
// `refrakt inject check -- <command>` (exit 0 allowed, 3 blocked by the
// built-in blocklist, anything else = error). Unit tested.
#pragma once

#include <string>

namespace refrakt::panel {

struct InjectCheck {
    enum State { Allowed, Blocked, Error } state = Error;
    std::string message;  // refusal reason / error text
    std::string profile;  // "steam_440 (profiles/steam_440.ini)" etc., from the `profile:` line
};

InjectCheck parseInjectCheck(int exitCode, const std::string& out, const std::string& err);

}  // namespace refrakt::panel
