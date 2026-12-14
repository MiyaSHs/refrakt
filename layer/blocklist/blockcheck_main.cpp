// SPDX-License-Identifier: MIT-0
// refrakt-blockcheck: injection blocklist check for the CLI / injector launcher.
//
//   refrakt-blockcheck -- <command ...>   check a launch command (+ current env)
//   refrakt-blockcheck --pid <pid>        check a running process
//   refrakt-blockcheck --checksum         print the list checksum
//
// Output (stdout, one line): "refrakt-blockcheck v1 ALLOWED" or
// "refrakt-blockcheck v1 BLOCKED <reason>". Exit: 0 allowed, 10 blocked,
// 11 list integrity failure, 2 usage. There are no override options.
#include "blocklist.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

extern char** environ;

using namespace refrakt::blocklist;

static int report(const Verdict& v) {
  if (!v.blocked) {
    std::printf("refrakt-blockcheck v1 ALLOWED\n");
    return 0;
  }
  std::printf("refrakt-blockcheck v1 BLOCKED %s\n", v.reason.c_str());
  return v.integrityFailure ? 11 : 10;
}

int main(int argc, char** argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--checksum") == 0) {
    std::printf("%016llx\n", static_cast<unsigned long long>(listChecksumRuntime()));
    return integrityOk() ? 0 : 11;
  }
  if (argc == 3 && std::strcmp(argv[1], "--pid") == 0) {
    std::string pid = argv[2];
    if (pid.empty() || pid.find_first_not_of("0123456789") != std::string::npos) return 2;
    if (isCompositorProcess(pid)) {
      std::string why;
      if (!integrityOk(&why)) return report(Verdict{true, true, why});
      std::printf("refrakt-blockcheck v1 ALLOWED\n");
      return 0;
    }
    return report(evaluate(gatherProcess(pid)));
  }
  int first = 1;
  if (argc >= 2 && std::strcmp(argv[1], "--") == 0) first = 2;
  if (first >= argc) {
    std::fprintf(stderr, "usage: refrakt-blockcheck -- <command ...> | --pid <pid> | --checksum\n");
    return 2;
  }
  std::vector<std::string> cmd(argv + first, argv + argc);
  std::vector<std::string> env;
  for (char** e = environ; e && *e; ++e) env.emplace_back(*e);
  return report(evaluate(gatherCommand(cmd, env)));
}
