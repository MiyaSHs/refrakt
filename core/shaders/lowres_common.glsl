// SPDX-License-Identifier: MIT-0
// Push constants shared by the low-resolution effect passes (core/lowres.cpp).
layout(push_constant) uniform PC {
  vec2 lowSize;
  vec2 fullSize;
  float invSigma2;  // 1 / (2 * sigma^2) of the colour range kernel
  float pad0, pad1, pad2;
} pc;
