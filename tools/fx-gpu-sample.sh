#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Runs ReShade .fx effects through the build-tree layer on vkcube inside a hidden
# kwin_wayland --virtual (nothing on a real monitor), one effect per run, with
# VK_LAYER_KHRONOS_validation below refrakt when it can be found.
#
# usage: tools/fx-gpu-sample.sh [-b BUILD] [-s SECS] [-r SHADER_ROOT] EFFECT ...
#   EFFECT = fx:<file>:<technique> (as `refrakt fx list` prints it), or "none"
#   e.g. tools/fx-gpu-sample.sh none fx:sweetfx/Shaders/SweetFX/LumaSharpen.fx:LumaSharpen
# env: NOVAL=1 (no validation), REFRAKT_FX_SPIRV (forwarded), VALIDATION_JSON
# Output: $WORK/out/<n>/{vkcube.log,layer.log,refrakt.ini}; one TSV line per effect
# on stdout: effect, exit (alive = still running when stopped), validation errors,
# layer errors, first message.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BUILD=$ROOT/build SECS=6
SHADERS=${REFRAKT_SHADER_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/refrakt/shaders}
WORK=${WORK:-${XDG_CACHE_HOME:-$HOME/.cache}/refrakt/fx-gpu-sample}
while getopts "b:s:r:" o; do
  case $o in b) BUILD=$OPTARG ;; s) SECS=$OPTARG ;; r) SHADERS=$OPTARG ;; *) exit 2 ;; esac
done
shift $((OPTIND - 1))

mkdir -p "$WORK/layers" "$WORK/rt" "$WORK/data" "$WORK/out"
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

sock=refrakt-fxs-$$
env -u DISPLAY -u WAYLAND_DISPLAY XDG_RUNTIME_DIR="$WORK/rt" \
  kwin_wayland --virtual --xwayland --width 1920 --height 1080 --socket $sock >"$WORK/kwin.log" 2>&1 &
kw=$!
trap 'kill -KILL $kw 2>/dev/null; rm -f "$WORK/rt/$sock" "$WORK/rt/$sock.lock"' EXIT
for _ in $(seq 100); do [ -S "$WORK/rt/$sock" ] && break; sleep 0.1; done

printf 'effect\texit\tvalidation_errors\tlayer_errors\tfirst_message\n'
n=0
for fx in "$@"; do
  n=$((n + 1))
  out=$WORK/out/$n
  rm -rf "$out" && mkdir -p "$out"
  chain=$fx
  [ "$fx" = none ] && chain=
  printf '[general]\nenabled = true\norder = manual\nchain = %s\n' "$chain" >"$out/refrakt.ini"
  mkdir -p "$WORK/rt/refrakt" && rm -f "$WORK/rt/refrakt/layer.log"
  env -u DISPLAY XDG_RUNTIME_DIR="$WORK/rt" WAYLAND_DISPLAY=$sock \
    XDG_DATA_HOME="$WORK/data" REFRAKT=1 REFRAKT_MODE=post REFRAKT_CONFIG="$out/refrakt.ini" \
    REFRAKT_SHADER_DIR="$SHADERS" REFRAKT_EFFECTS_DIR="$BUILD/shaders/effects" \
    VK_ADD_LAYER_PATH="$WORK/layers" VK_INSTANCE_LAYERS=$LAYERS \
    VK_KHRONOS_VALIDATION_DUPLICATE_MESSAGE_LIMIT=5 \
    vkcube --wsi wayland --width 1280 --height 720 >"$out/vkcube.log" 2>&1 &
  app=$!
  sleep "$SECS"
  if kill -0 $app 2>/dev/null; then st=alive; kill -KILL $app 2>/dev/null; wait $app 2>/dev/null
  else wait $app; st=$?; fi
  cp "$WORK/rt/refrakt/layer.log" "$out/" 2>/dev/null
  verr=$(grep -c 'Validation Error' "$out/vkcube.log")
  lerr=$(grep -ciE 'error|failed' "$out/layer.log" 2>/dev/null)
  first=$(grep -m1 -oE 'Validation Error: \[ [^ ]+ \]' "$out/vkcube.log")
  [ -z "$first" ] && first=$(grep -m1 -iE 'error|failed' "$out/layer.log" 2>/dev/null | cut -c1-160)
  printf '%s\t%s\t%s\t%s\t%s\n' "$fx" "$st" "$verr" "${lerr:-0}" "$first"
done
