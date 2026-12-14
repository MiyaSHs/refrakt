#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Runs the build-tree layer inside a nested gamescope (--backend sdl) in a hidden
# kwin_wayland --virtual, with VK_LAYER_KHRONOS_validation (+ sync validation) on
# the gamescope process only. Nothing is shown on a real monitor.
#
# usage: tools/gpu-validate.sh [-b BUILD] [-s SECS] [-a "APP ARGS"] NAME=CHAIN ...
#   e.g. tools/gpu-validate.sh sharpen=sharpen taa="taa, sharpen" fog=fog_depth
# env:  VALIDATION_JSON   manifest of VK_LAYER_KHRONOS_validation (auto-detected;
#                         Steam's runtime ships a self-contained one)
#       NOVAL=1           run without validation
#       EXTRAENV="K=V .." extra env for gamescope (e.g. REFRAKT_DEPTH_SHM=1)
# Depth effects need refraktd listening on $WORK/rt/refrakt/depthd.sock, e.g.
#   XDG_RUNTIME_DIR=$WORK/rt build/daemon/refraktd --model <onnx> &
# Output: $WORK/out/NAME/{gs.log,layer.log,stats.json}; prints VUID counts + GPU ms.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BUILD=$ROOT/build SECS=10 APP="vkcube"
WORK=${WORK:-${XDG_CACHE_HOME:-$HOME/.cache}/refrakt/gpu-validate}
while getopts "b:s:a:" o; do
  case $o in b) BUILD=$OPTARG ;; s) SECS=$OPTARG ;; a) APP=$OPTARG ;; *) exit 2 ;; esac
done
shift $((OPTIND - 1))

mkdir -p "$WORK/layers" "$WORK/rt/refrakt" "$WORK/data/vulkan/implicit_layer.d" "$WORK/ini"
chmod 700 "$WORK/rt"
cp "$BUILD/layer/VkLayer_refrakt_dev.json" "$WORK/layers/"
VJ=${VALIDATION_JSON:-}
if [ -z "$VJ" ]; then
  for d in /usr/share/vulkan/explicit_layer.d /etc/vulkan/explicit_layer.d "$HOME/.local/share/vulkan/explicit_layer.d"; do
    [ -f "$d/VkLayer_khronos_validation.json" ] && VJ=$d/VkLayer_khronos_validation.json && break
  done
fi
if [ -z "$VJ" ] && [ -f "$HOME/.local/share/Steam/steamrt64/libVkLayer_khronos_validation.so" ]; then
  VJ=$WORK/layers/VkLayer_khronos_validation.json
  cat >"$VJ" <<EOF
{"file_format_version":"1.2.0","layer":{"name":"VK_LAYER_KHRONOS_validation","type":"GLOBAL",
 "library_path":"$HOME/.local/share/Steam/steamrt64/libVkLayer_khronos_validation.so",
 "api_version":"1.4.300","implementation_version":"1","description":"Khronos validation"}}
EOF
fi
[ -n "$VJ" ] && [ "$VJ" != "$WORK/layers/VkLayer_khronos_validation.json" ] && cp "$VJ" "$WORK/layers/"
LAYERS=VK_LAYER_REFRAKT_post
[ -z "${NOVAL:-}" ] && [ -n "$VJ" ] && LAYERS=$LAYERS:VK_LAYER_KHRONOS_validation
# Known gamescope-own errors (present with refrakt disabled too).
FILTER=VUID-VkWriteDescriptorSet-descriptorType-09506,VUID-VkWriteDescriptorSet-descriptorType-00332
FILTER=$FILTER,VUID-VkMemoryAllocateInfo-pNext-pNext,VUID-VkImageCreateInfo-pNext-pNext
FILTER=$FILTER,VUID-vkGetImageSubresourceLayout-image-07790,VUID-vkBindImageMemory-memory-02728
FILTER=$FILTER,VUID-VkSwapchainCreateInfoKHR-imageFormat-01273,SYNC-HAZARD-PRESENT-AFTER-WRITE

for spec in "$@"; do
  name=${spec%%=*} chain=${spec#*=}
  out=$WORK/out/$name
  rm -rf "$out" && mkdir -p "$out"
  printf '[general]\nenabled = true\norder = manual\nchain = %s\n' "$chain" >"$out/refrakt.ini"
  sock=refrakt-gv-$$-$name
  rm -f "$WORK/rt/$sock" "$WORK/rt/$sock.lock"
  env -u DISPLAY -u WAYLAND_DISPLAY XDG_RUNTIME_DIR="$WORK/rt" \
    kwin_wayland --virtual --xwayland --width 1920 --height 1080 --socket $sock >"$out/kwin.log" 2>&1 &
  kw=$!
  for _ in $(seq 50); do [ -S "$WORK/rt/$sock" ] && break; sleep 0.1; done
  rm -f "$WORK/rt/refrakt/stats.json" "$WORK/rt/refrakt/layer.log"
  # shellcheck disable=SC2086
  env -u DISPLAY XDG_RUNTIME_DIR="$WORK/rt" WAYLAND_DISPLAY=$sock SDL_VIDEODRIVER=wayland \
    XDG_DATA_HOME="$WORK/data" REFRAKT=1 REFRAKT_MODE=post REFRAKT_CONFIG="$out/refrakt.ini" \
    REFRAKT_EFFECTS_DIR="$BUILD/shaders/effects" VK_ADD_LAYER_PATH="$WORK/layers" VK_INSTANCE_LAYERS=$LAYERS \
    VK_KHRONOS_VALIDATION_VALIDATE_SYNC=true VK_KHRONOS_VALIDATION_DUPLICATE_MESSAGE_LIMIT=20 \
    VK_KHRONOS_VALIDATION_MESSAGE_ID_FILTER=$FILTER ${EXTRAENV:-} \
    gamescope --backend sdl -W 1920 -H 1080 -w 1920 -h 1080 -r 60 -- \
    env -u REFRAKT -u REFRAKT_MODE -u REFRAKT_CONFIG -u VK_INSTANCE_LAYERS -u VK_ADD_LAYER_PATH \
    -u REFRAKT_EFFECTS_DIR $APP >"$out/gs.log" 2>&1 &
  gs=$!
  sleep "$SECS"
  cp "$WORK/rt/refrakt/stats.json" "$WORK/rt/refrakt/layer.log" "$out/" 2>/dev/null
  kids=$(pgrep -P $gs)
  kill -TERM $gs 2>/dev/null; sleep 1.5          # never SIGINT gamescope (driver segfault)
  kill -KILL $gs $kids $kw 2>/dev/null
  rm -f "$WORK/rt/$sock" "$WORK/rt/$sock.lock"
  wait 2>/dev/null
  echo "== $name: $(grep -c 'Validation Error' "$out/gs.log") validation errors"
  grep -oE "Validation Error: \[ [^ ]+ \]" "$out/gs.log" | sort | uniq -c | sort -rn | head -5
  python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print('  fps',d.get('fps'),'gpu_ms',d.get('gpu_ms'),'warnings',d.get('warnings'))" \
    "$out/stats.json" 2>/dev/null || echo "  (no stats.json)"
done
