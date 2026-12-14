// SPDX-License-Identifier: MIT-0
#include "inject_logic.h"

#include <sstream>

namespace refrakt::panel {

namespace {
std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}
std::string stripPrefix(std::string l) {
    // CLI warnings look like "refrakt: injection refused: <why>"
    for (const char* p : {"refrakt: ", "injection refused: "})
        if (l.rfind(p, 0) == 0) l = l.substr(std::string(p).size());
    return l;
}
}  // namespace

InjectCheck parseInjectCheck(int exitCode, const std::string& out, const std::string& err) {
    InjectCheck r;
    std::istringstream so(out);
    for (std::string l; std::getline(so, l);) {
        l = trim(l);
        if (l.rfind("profile:", 0) == 0) r.profile = trim(l.substr(8));
    }
    if (exitCode == 0) {
        r.state = InjectCheck::Allowed;
        return r;
    }
    // First stderr line carries the reason (the second one is the generic hint).
    std::istringstream se(err);
    std::string first;
    for (std::string l; std::getline(se, l);) {
        l = trim(l);
        if (!l.empty()) {
            first = l;
            break;
        }
    }
    r.state = exitCode == 3 ? InjectCheck::Blocked : InjectCheck::Error;
    r.message = stripPrefix(first);
    if (r.message.empty())
        r.message = exitCode == 3 ? "on the injection blocklist" : "refrakt inject check failed";
    return r;
}

}  // namespace refrakt::panel
