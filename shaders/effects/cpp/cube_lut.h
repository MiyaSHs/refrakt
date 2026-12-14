// SPDX-License-Identifier: MIT-0
// .cube 3D LUT parsing (Adobe/Resolve text format). Pure logic, no Vulkan.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace refrakt::fx {

struct CubeLut {
    std::string title;
    uint32_t size = 0;                      // N (N^3 entries)
    float domainMin[3] = {0.f, 0.f, 0.f};
    float domainMax[3] = {1.f, 1.f, 1.f};
    std::vector<float> rgb;                 // N^3 * 3, red fastest, then green, then blue
};

// Parse .cube text. Only 3D LUTs (LUT_3D_SIZE 2..256). On failure returns
// nullopt and writes a message to *err (if given).
std::optional<CubeLut> parseCube(std::string_view text, std::string* err = nullptr);
std::optional<CubeLut> loadCubeFile(const std::string& path, std::string* err = nullptr);

// IEEE 754 binary16 conversion (round to nearest even, handles inf/nan/denormals).
uint16_t floatToHalf(float f);
float halfToFloat(uint16_t h);

// RGBA16F texel data for a VK_IMAGE_TYPE_3D upload (alpha = 1).
std::vector<uint16_t> cubeToRgba16f(const CubeLut& lut);

// $REFRAKT_LUT_DIR, else $XDG_CONFIG_HOME/refrakt/luts, else ~/.config/refrakt/luts.
std::string defaultLutDir();
// Sorted list of *.cube (case-insensitive) full paths in dir.
std::vector<std::string> listCubeFiles(const std::string& dir);
// $REFRAKT_LUT if set, else listCubeFiles(defaultLutDir())[index] (clamped). Empty if none.
std::string resolveLutPath(int index);

}  // namespace refrakt::fx
