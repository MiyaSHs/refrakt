// SPDX-License-Identifier: MIT-0
#include "dlss_logic.h"

#include <cstdio>
#include <cmath>
#include <cstring>

using namespace refrakt::dlss;

static int fails = 0;
#define CHECK(c)                                                  \
  do {                                                            \
    if (!(c)) {                                                   \
      std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); \
      ++fails;                                                    \
    }                                                             \
  } while (0)

int main() {
  // BYO dir resolution
  CHECK(byoDirFromEnv("/x/ngx", "/d", "/h") == "/x/ngx");
  CHECK(byoDirFromEnv(nullptr, "/d", "/h") == "/d/refrakt/ngx");
  CHECK(byoDirFromEnv("", "", "/h") == "/h/.local/share/refrakt/ngx");
  CHECK(byoDirFromEnv(nullptr, nullptr, nullptr).empty());

  // BYO core first, then the soname
  auto c = coreLibraryCandidates("/b");
  CHECK(c.size() == 2 && c[0] == "/b/libnvidia-ngx.so.1" && c[1] == "libnvidia-ngx.so.1");
  CHECK(coreLibraryCandidates("").size() == 1);

  // feature paths: BYO only if it exists; no duplicates
  auto p = featureSearchPaths("/b", true, "/usr/lib");
  CHECK(p.size() == 2 && p[0] == "/b" && p[1] == "/usr/lib");
  CHECK(featureSearchPaths("/b", false, "/usr/lib").size() == 1);
  CHECK(featureSearchPaths("/usr/lib", true, "/usr/lib").size() == 1);
  CHECK(featureSearchPaths("", true, "").empty());

  // MV scale
  CHECK(mvScale(false).x == 1.f && mvScale(false).y == 1.f);
  CHECK(mvScale(true).x == -1.f && mvScale(true).y == -1.f);

  // model dir + NGX config file
  CHECK(modelDirFrom("/m", "/b", true) == "/m");
  CHECK(modelDirFrom(nullptr, "/b", true) == "/b/models");
  CHECK(modelDirFrom("", "/b", false).empty());
  CHECK(ngxConfJson("/a\"b").find("\"ngx_models_path\": \"/a\\\"b\"") != std::string::npos);
  CHECK(ngxConfJson("/m").find("file_format_version") != std::string::npos);

  // shutdown policy
  CHECK(shutdownAction(0, true, nullptr) == ShutdownAction::Shutdown);
  CHECK(shutdownAction(1, true, nullptr) == ShutdownAction::None);
  CHECK(shutdownAction(0, false, nullptr) == ShutdownAction::None);
  CHECK(shutdownAction(0, true, "0") == ShutdownAction::None);
  CHECK(shutdownAction(0, true, "1") == ShutdownAction::Shutdown);

  // results
  CHECK(succeeded(1));
  CHECK(!succeeded(0xBAD00000u));
  CHECK(!succeeded(0xBAD0000Cu));
  CHECK(std::strcmp(resultName(0xBAD0000Cu), "OutOfDate") == 0);
  CHECK(std::strcmp(resultName(1), "Success") == 0);
  CHECK(std::strcmp(resultName(12345), "Unknown") == 0);

  // camera matrices (row-vector, row-major, reversed-Z)
  {
    float id[16];
    identityMatrix(id);
    CHECK(id[0] == 1.f && id[5] == 1.f && id[10] == 1.f && id[15] == 1.f && id[1] == 0.f && id[4] == 0.f);
    float m[16];
    viewToClipMatrix(90.f, 2.f, 1.f, 40.f, m);
    auto clip = [&](float x, float y, float z, float* o) {
      for (int c = 0; c < 4; ++c) o[c] = x * m[0 * 4 + c] + y * m[1 * 4 + c] + z * m[2 * 4 + c] + m[3 * 4 + c];
    };
    float o[4];
    clip(0, 0, 1, o);  // near plane -> depth 1
    CHECK(std::fabs(o[2] / o[3] - 1.f) < 1e-5f);
    clip(0, 0, 40, o);  // far plane -> depth 0
    CHECK(std::fabs(o[2] / o[3]) < 1e-5f);
    clip(0, 0, 4, o);  // relative inverse depth of z=4 with ratio 40: (40-4)/(4*39)
    CHECK(std::fabs(o[2] / o[3] - 36.f / 156.f) < 1e-5f);
    clip(2 * 5, 5, 5, o);  // tan(45)=1: x = aspect*z, y = z -> NDC (1, 1)
    CHECK(std::fabs(o[0] / o[3] - 1.f) < 1e-5f && std::fabs(o[1] / o[3] - 1.f) < 1e-5f);
  }

  if (fails) return 1;
  std::puts("dlss_logic ok");
  return 0;
}
