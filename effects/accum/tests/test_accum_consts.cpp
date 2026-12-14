// SPDX-License-Identifier: MIT-0
#include "accum_consts.h"

#include <cmath>
#include <cstdio>

using namespace refrakt::accum;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
  const auto c = makeFsr2Constants(1920, 1080, 3, 0.016f);
  CHECK(c.renderSize[0] == 1920 && c.displaySize[1] == 1080);
  CHECK(c.lumaMipDimensions[0] == 60 && c.lumaMipDimensions[1] == 33);
  CHECK(c.frameIndex == 3);
  CHECK(std::fabs(c.motionVectorScale[0] * 1920.0f - 1.0f) < 1e-6f);
  CHECK(c.deviceToViewDepth[0] < 0.0f && c.deviceToViewDepth[1] > 0.0f);  // inverted, finite (ffx_fsr2.cpp)
  const auto s = makeSpd(1920, 1080);
  CHECK(s.groupsX == 30 && s.groupsY == 17 && s.c.numWorkGroups == 510 && s.c.mips == 10);
  CHECK(lumaMipLevels(1920, 1080) == 10);  // 960x540 chain; SPD writes up to mip mips-1 = 9
  CHECK(lumaMipLevels(3840, 2160) == makeSpd(3840, 2160).c.mips);
  CHECK(makeFsr2Constants(1, 1, 0, 5.0f).deltaTime == 1.0f);
  if (!fails) std::printf("ok\n");
  return fails ? 1 : 0;
}
