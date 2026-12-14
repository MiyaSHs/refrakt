// SPDX-License-Identifier: MIT-0
// Bench helpers: load an image as RGBA8, save a 16-bit grey PNG.
#include "image_io.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

#ifdef REFRAKT_HAVE_PNG
#include <png.h>
#endif

namespace refrakt::depthd {

namespace {
bool loadPpm(const std::string& path, Image& img, std::string& err) {
  std::ifstream f(path, std::ios::binary);
  std::string magic;
  f >> magic;
  if (magic != "P6") {
    err = "unsupported image (need PNG or binary PPM)";
    return false;
  }
  auto skip = [&] {
    f >> std::ws;
    while (f.peek() == '#') {
      std::string l;
      std::getline(f, l);
      f >> std::ws;
    }
  };
  uint32_t w, h, maxv;
  skip(); f >> w; skip(); f >> h; skip(); f >> maxv;
  f.get();
  if (!f || maxv != 255 || !w || !h) {
    err = "bad PPM header";
    return false;
  }
  std::vector<uint8_t> rgb(size_t(w) * h * 3);
  f.read(reinterpret_cast<char*>(rgb.data()), rgb.size());
  if (!f) {
    err = "short PPM";
    return false;
  }
  img.w = w;
  img.h = h;
  img.rgba.resize(size_t(w) * h * 4);
  for (size_t i = 0; i < size_t(w) * h; ++i) {
    memcpy(&img.rgba[i * 4], &rgb[i * 3], 3);
    img.rgba[i * 4 + 3] = 255;
  }
  return true;
}
}  // namespace

bool loadImage(const std::string& path, Image& img, std::string& err) {
#ifdef REFRAKT_HAVE_PNG
  png_image p{};
  p.version = PNG_IMAGE_VERSION;
  if (png_image_begin_read_from_file(&p, path.c_str())) {
    p.format = PNG_FORMAT_RGBA;
    img.w = p.width;
    img.h = p.height;
    img.rgba.resize(PNG_IMAGE_SIZE(p));
    if (!png_image_finish_read(&p, nullptr, img.rgba.data(), 0, nullptr)) {
      err = p.message;
      png_image_free(&p);
      return false;
    }
    return true;
  }
  png_image_free(&p);
#endif
  return loadPpm(path, img, err);
}

bool saveGrey16(const std::string& path, const uint16_t* halfs, uint32_t w, uint32_t h,
                float (*toFloat)(uint16_t), std::string& err) {
  std::vector<uint16_t> v(size_t(w) * h);
  for (size_t i = 0; i < v.size(); ++i) {
    float f = toFloat(halfs[i]);
    f = f < 0 ? 0 : f > 1 ? 1 : f;
    v[i] = uint16_t(f * 65535.f + 0.5f);
  }
#ifdef REFRAKT_HAVE_PNG
  png_image p{};
  p.version = PNG_IMAGE_VERSION;
  p.width = w;
  p.height = h;
  p.format = PNG_FORMAT_LINEAR_Y;  // 16-bit grey
  if (!png_image_write_to_file(&p, path.c_str(), 0, v.data(), 0, nullptr)) {
    err = p.message;
    return false;
  }
  return true;
#else
  // PGM 16-bit big endian.
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) {
    err = "cannot write " + path;
    return false;
  }
  fprintf(f, "P5\n%u %u\n65535\n", w, h);
  for (uint16_t x : v) {
    uint8_t b[2] = {uint8_t(x >> 8), uint8_t(x)};
    fwrite(b, 1, 2, f);
  }
  fclose(f);
  return true;
#endif
}

}  // namespace refrakt::depthd
