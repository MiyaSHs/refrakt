// SPDX-License-Identifier: MIT-0
// REFRAKT_FAULT_DEVICE_LOST (refrakt/fault.h): fires exactly once, on the Nth call.
#include <cstdlib>

#include <refrakt/fault.h>

#include "check.h"

int main()
{
    setenv("REFRAKT_FAULT_DEVICE_LOST", "3", 1);  // read once, on the first call
    CHECK_EQ(refrakt::faultDeviceLostAt(), 3L);
    CHECK(!refrakt::faultDeviceLostNow());
    CHECK(!refrakt::faultDeviceLostNow());
    CHECK(refrakt::faultDeviceLostNow());
    for (int i = 0; i < 100; ++i) CHECK(!refrakt::faultDeviceLostNow());
    return g_failures ? 1 : 0;
}
