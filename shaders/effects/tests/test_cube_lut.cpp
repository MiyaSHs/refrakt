// SPDX-License-Identifier: MIT-0
// Unit tests for the .cube parser and half-float conversion.
#include "cube_lut.h"

#include <cmath>
#include <cstdio>
#include <string>

using namespace refrakt::fx;

static int failures = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++failures;                                                \
        }                                                              \
    } while (0)

int main()
{
    // Identity 2^3 LUT with comments, title, domain.
    std::string ok =
        "# comment\nTITLE \"id\"\nLUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n"
        "0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1  # last\n";
    std::string err;
    auto lut = parseCube(ok, &err);
    CHECK(lut.has_value());
    if (lut) {
        CHECK(lut->title == "id");
        CHECK(lut->size == 2);
        CHECK(lut->rgb.size() == 24);
        CHECK(lut->rgb[3] == 1.f && lut->rgb[4] == 0.f);  // red fastest
        auto t = cubeToRgba16f(*lut);
        CHECK(t.size() == 32);
        CHECK(halfToFloat(t[4]) == 1.f && halfToFloat(t[7]) == 1.f);
    }
    // CRLF + no trailing newline + LUT_3D_INPUT_RANGE
    std::string crlf = "LUT_3D_SIZE 2\r\nLUT_3D_INPUT_RANGE 0 2\r\n";
    for (int i = 0; i < 8; ++i) crlf += "0.5 0.5 0.5\r\n";
    crlf.pop_back(); crlf.pop_back();
    lut = parseCube(crlf, &err);
    CHECK(lut.has_value());
    if (lut) CHECK(lut->domainMax[1] == 2.f);

    CHECK(!parseCube("LUT_3D_SIZE 2\n0 0 0\n", &err));               // too few
    CHECK(!err.empty());
    CHECK(!parseCube("0 0 0\n", &err));                              // no size
    CHECK(!parseCube("LUT_1D_SIZE 4\n", &err));                      // 1D
    CHECK(!parseCube("LUT_3D_SIZE 2\n0 0 x\n", &err));               // garbage
    CHECK(!parseCube("LUT_3D_SIZE 1\n", &err));                      // size too small
    CHECK(!parseCube("LUT_3D_SIZE 2\nDOMAIN_MIN 1 1 1\nDOMAIN_MAX 0 0 0\n"
                     "0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n", &err));

    // Half floats
    CHECK(floatToHalf(0.f) == 0x0000);
    CHECK(floatToHalf(1.f) == 0x3c00);
    CHECK(floatToHalf(-2.f) == 0xc000);
    CHECK(floatToHalf(65504.f) == 0x7bff);
    CHECK(floatToHalf(1e6f) == 0x7c00);
    CHECK(floatToHalf(5.9604645e-8f) == 0x0001);  // smallest denormal
    CHECK((floatToHalf(NAN) & 0x7c00) == 0x7c00 && (floatToHalf(NAN) & 0x3ff));
    for (float f : {0.1f, 0.5f, 0.333f, 3.14159f, 1e-5f, 100.f}) {
        float r = halfToFloat(floatToHalf(f));
        CHECK(std::fabs(r - f) <= std::fabs(f) * 1e-3f + 1e-7f);
    }
    for (uint32_t h = 0; h < 0x7c00; ++h) CHECK(floatToHalf(halfToFloat(uint16_t(h))) == h);

    if (failures) std::fprintf(stderr, "%d failure(s)\n", failures);
    else std::puts("cube_lut: all tests passed");
    return failures ? 1 : 0;
}
