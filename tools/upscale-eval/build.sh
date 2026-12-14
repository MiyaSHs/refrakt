#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Builds refrakt-upscale-eval and its SPIR-V into OUT (default ~/.cache/refrakt/upscale-eval/bin).
# The FSR 1 / SGSR 1 / NIS headers come from the gamescope source tree that
# `refrakt gamescope update` keeps in ~/.cache/refrakt/gamescope-src (GAMESCOPE_SRC to override),
# so the eval runs the exact shaders of `gamescope -F fsr|sgsr|nis`. Nothing is copied into refrakt.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:-$HOME/.cache/refrakt/upscale-eval/bin}
gs=${GAMESCOPE_SRC:-$HOME/.cache/refrakt/gamescope-src}/src
mkdir -p "$out"
for s in linear easu rcas sgsr nis; do
    glslangValidator -V --target-env vulkan1.2 -I"$gs/shaders" -I"$gs/shaders/NVIDIAImageScaling/NIS" \
        "$here/shaders/ue_$s.comp" -o "$out/ue_$s.spv" >/dev/null
done
g++ -std=c++20 -O2 -Wall -Wno-unused-function -Wno-missing-field-initializers \
    -I"$gs/shaders" -I"$gs/shaders/NVIDIAImageScaling/NIS" -I"$root/fx/third_party/stb" \
    "$here/upscale_eval.cpp" -o "$out/refrakt-upscale-eval" -lvulkan
echo "built $out/refrakt-upscale-eval"
