// SPDX-License-Identifier: MIT-0
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace refrakt::depthd {

struct Image {
  uint32_t w = 0, h = 0;
  std::vector<uint8_t> rgba;
};

bool loadImage(const std::string& path, Image& img, std::string& err);  // PNG (if built with libpng) or PPM
bool saveGrey16(const std::string& path, const uint16_t* halfs, uint32_t w, uint32_t h,
                float (*toFloat)(uint16_t), std::string& err);

}  // namespace refrakt::depthd
