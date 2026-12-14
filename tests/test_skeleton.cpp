// SPDX-License-Identifier: MIT-0
// Placeholder test proving the build and test harness work.
// Real tests (effect auto-order, providers) are added in later M1 stages.

#include <cstdio>
#include <string_view>

int main()
{
    constexpr std::string_view name = "refrakt";
    static_assert(name.size() == 7);
    std::puts("skeleton test ok");
    return 0;
}
