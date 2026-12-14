#!/usr/bin/env bash
# SPDX-License-Identifier: MIT-0
# Run a command with the *build-tree* refrakt layer and a scratch environment,
# so an installed refrakt (~/.local/share/vulkan/implicit_layer.d/refrakt.json,
# same layer name) never shadows the build, and the user's ~/.config/refrakt,
# ~/.local/share/refrakt and $XDG_RUNTIME_DIR/refrakt/layer.log are untouched.
#
#   tools/layer-test-env.sh [-b BUILD] [-c INI] [-w SCRATCH] [-m post|injector] -- CMD...
#
# Sets: XDG_DATA_HOME=SCRATCH/data (empty), REFRAKT_CONFIG=SCRATCH/refrakt.ini
# (copy of INI, or an empty-chain default), REFRAKT_LOG_FILE=SCRATCH/layer.log,
# REFRAKT_EFFECTS_DIR=BUILD/shaders/effects, VK_ADD_IMPLICIT_LAYER_PATH=SCRATCH/layer
# (only the dev manifest), REFRAKT=1, REFRAKT_MODE (default injector).
# The implicit-layer path keeps refrakt above gamescope's WSI layer (HDR colour
# space visible); VK_INSTANCE_LAYERS would put it below.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
build="$here/build"; ini=""; work=""; mode=injector
while [ $# -gt 0 ]; do
  case "$1" in
    -b) build=$2; shift 2 ;;
    -c) ini=$2; shift 2 ;;
    -w) work=$2; shift 2 ;;
    -m) mode=$2; shift 2 ;;
    --) shift; break ;;
    *) echo "usage: $0 [-b BUILD] [-c INI] [-w SCRATCH] [-m MODE] -- CMD..." >&2; exit 2 ;;
  esac
done
[ $# -gt 0 ] || { echo "$0: no command" >&2; exit 2; }
manifest="$build/layer/VkLayer_refrakt_dev.json"
[ -f "$manifest" ] || { echo "$0: $manifest missing (build first)" >&2; exit 2; }
if [ -z "$work" ]; then work=$(mktemp -d "${TMPDIR:-/tmp}/refrakt-test.XXXXXX"); fi
mkdir -p "$work/data" "$work/layer"
cp "$manifest" "$work/layer/"
if [ -n "$ini" ]; then cp "$ini" "$work/refrakt.ini"
elif [ ! -f "$work/refrakt.ini" ]; then printf '[general]\nenabled = true\nchain =\n' > "$work/refrakt.ini"; fi
exec env -u VK_INSTANCE_LAYERS -u VK_LOADER_LAYERS_ENABLE \
  XDG_DATA_HOME="$work/data" REFRAKT_CONFIG="$work/refrakt.ini" REFRAKT_LOG_FILE="$work/layer.log" \
  REFRAKT_EFFECTS_DIR="$build/shaders/effects" VK_ADD_IMPLICIT_LAYER_PATH="$work/layer" \
  REFRAKT=1 REFRAKT_MODE="$mode" "$@"
