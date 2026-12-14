// SPDX-License-Identifier: MIT-0
// Bindings of refrakt-upscale-eval (tools/upscale-eval/upscale_eval.cpp): every pass gets
// 0 = uniform block, 1 = output storage image (rgba8), 2 = input (linear clamp sampler),
// 3/4 = NIS coefficient tables. The algorithm headers are gamescope's own copies
// (ffx_fsr1.h, sgsr1.h, NIS_Scaler.h), included from the gamescope source tree at compile
// time, so the eval runs exactly what `gamescope -F fsr|sgsr|nis` runs.
layout(binding = 1, rgba8) writeonly uniform image2D dst;
layout(binding = 2) uniform sampler2D s_in;
