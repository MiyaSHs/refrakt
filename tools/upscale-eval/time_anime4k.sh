#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Rough GPU cost of Anime4K (mpv hook shaders) through ffmpeg's libplacebo filter: wall time of
# 300 frames with the shader minus without it (same upload/download/encode), per frame.
# Only an estimate (pipelined GPU work, shared GPU); docs/upscale.md says so.
#   time_anime4k.sh ANIME4K_GLSL_DIR IN_1920x1080.png IN_2560x1440.png
set -u
A=$1
run() {  # in w h extra -> seconds
    env -u DISPLAY -u WAYLAND_DISPLAY ffmpeg -hide_banner -loglevel info -nostats -benchmark -init_hw_device vulkan \
        -loop 1 -framerate 60 -t 5 -i "$1" \
        -vf "libplacebo=w=$2:h=$3$4:upscaler=ewa_lanczos:downscaler=mitchell:dithering=none:format=rgb24" \
        -f null - 2>&1 | sed -n 's/^bench:.*rtime=\([0-9.]*\)s.*/\1/p'
}
for pair in "$2 2560 1440" "$3 3840 2160"; do
    set -- $pair
    base=$(run "$1" "$2" "$3" "")
    echo "{\"in\": \"$(basename "$1")\", \"out\": \"${2}x${3}\", \"variant\": \"none\", \"s\": $base}"
    for s in Upscale/Anime4K_Upscale_CNN_x2_M.glsl Upscale/Anime4K_Upscale_CNN_x2_VL.glsl; do
        t=$(run "$1" "$2" "$3" ":custom_shader_path=$A/$s")
        echo "{\"in\": \"$(basename "$1")\", \"out\": \"${2}x${3}\", \"variant\": \"$(basename "$s" .glsl)\", \"s\": $t, \"ms_per_frame_extra\": $(awk -v t="$t" -v b="$base" 'BEGIN{printf "%.3f", (t - b) * 1000 / 300}')}"
    done
done
