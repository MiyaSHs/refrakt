#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Renders a static image through the build-tree layer (post mode) and dumps the
# processed frame. mpv shows IMAGE (Vulkan, gpu-next) fullscreen in a hidden
# kwin_wayland --virtual (never the real session); depth comes from a fixed .npy
# ($REFRAKT_DEPTH_FILE, e.g. a REFRAKT_DUMP depth.npy) so refraktd is not needed.
# Audio is off (mpv --no-audio, dummy Pulse/PipeWire).
#
# usage: tools/visual-qa/static.sh [-b BUILD] [-d DEPTH.npy] [-x EXTRA.ini] [-s SECS] [-g WxH] [-v] IMAGE CHAIN OUTDIR
#   -v = IMAGE is a video clip, played in a loop (moving content: motion provider / temporal .fx tests)
#   CHAIN = comma list for [general] chain (may be empty for a passthrough baseline)
#   -g WxH = virtual output size (default 1920x1080; e.g. 3840x2160 with a 4K IMAGE for 4K timing)
#   EXTRA.ini is appended to the generated refrakt.ini ([effect.x] params, [fx] ...)
#   env: QA_ENV="VAR=x ..." extra env for the app; QA_MIN_FREE_MB (2500); QA_DUMP_EVERY (30);
#        QA_KEEP_DUMPS=1 keeps every dump in OUTDIR/dumps/
#        QA_STATS_POLL=N samples stats.json every 0.25 s during the last N s into
#        OUTDIR/stats.jsonl (per-pass GPU ms over many frames: take the median/min
#        on a shared GPU; tools/visual-qa/gpu_cost.py summarises it)
# Output: OUTDIR/{source.png,processed.png,*.npy,info.json,layer.log,stats.json}
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BUILD=$ROOT/build DEPTH="" EXTRA="" SECS=8 GEOM=1920x1080 VIDEO=0
while getopts "b:d:x:s:g:v" o; do
  case $o in b) BUILD=$OPTARG ;; d) DEPTH=$OPTARG ;; x) EXTRA=$OPTARG ;; s) SECS=$OPTARG ;; g) GEOM=$OPTARG ;; v) VIDEO=1 ;; *) exit 2 ;; esac
done
shift $((OPTIND - 1))
[ $# -eq 3 ] || { echo "usage: $0 [-b BUILD] [-d DEPTH.npy] [-x EXTRA.ini] [-s SECS] [-g WxH] [-v] IMAGE CHAIN OUTDIR" >&2; exit 2; }
IMG=$1 CHAIN=$2 OUT=$3
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ -n "$free" ] && [ "$free" -lt "${QA_MIN_FREE_MB:-2500}" ]; then
  echo "GPU has only ${free} MiB free, not starting" >&2; exit 3
fi
W=$(mktemp -d "${TMPDIR:-/tmp}/refrakt-static.XXXXXX")
mkdir -p "$W/rt" "$W/layer" "$W/data" "$OUT"
chmod 700 "$W/rt"
cp "$BUILD/layer/VkLayer_refrakt_dev.json" "$W/layer/"
printf '[general]\nenabled = true\norder = manual\nchain = %s\n' "$CHAIN" >"$W/refrakt.ini"
[ -n "$EXTRA" ] && cat "$EXTRA" >>"$W/refrakt.ini"
cp "$W/refrakt.ini" "$OUT/refrakt.ini"
sock=rfx-static-$$
env -u DISPLAY -u WAYLAND_DISPLAY XDG_RUNTIME_DIR="$W/rt" \
  kwin_wayland --virtual --width "${GEOM%x*}" --height "${GEOM#*x}" --socket $sock >"$W/kwin.log" 2>&1 &
kw=$!
app=
trap 'kill -KILL $app $kw 2>/dev/null; rm -rf "$W"' EXIT
for _ in $(seq 100); do [ -S "$W/rt/$sock" ] && break; sleep 0.1; done
dep=()
[ -n "$DEPTH" ] && dep=(REFRAKT_DEPTH_FILE="$DEPTH")
play=(--image-display-duration=inf --vf=lavfi="[loop=loop=-1:size=1,setpts=N/60/TB]")
[ "$VIDEO" = 1 ] && play=(--loop-file=inf)
# shellcheck disable=SC2086
env -u DISPLAY -u VK_INSTANCE_LAYERS -u VK_LOADER_LAYERS_ENABLE XDG_RUNTIME_DIR="$W/rt" WAYLAND_DISPLAY=$sock \
  PULSE_SERVER=unix:/nonexistent SDL_AUDIODRIVER=dummy PIPEWIRE_REMOTE=none \
  XDG_DATA_HOME="$W/data" REFRAKT=1 REFRAKT_MODE=post REFRAKT_CONFIG="$W/refrakt.ini" \
  REFRAKT_LOG_FILE="$OUT/layer.log" REFRAKT_EFFECTS_DIR="$BUILD/shaders/effects" \
  VK_ADD_IMPLICIT_LAYER_PATH="$W/layer" "${dep[@]}" \
  REFRAKT_DUMP="$W/dump" REFRAKT_DUMP_EVERY="${QA_DUMP_EVERY:-30}" REFRAKT_DUMP_MAX=100 \
  ${QA_ENV:-} \
  mpv --no-config --no-audio --vo=gpu-next --gpu-api=vulkan --gpu-context=waylandvk --fullscreen \
  "${play[@]}" --no-osc --no-input-default-bindings --video-unscaled=yes \
  "$IMG" >"$W/mpv.log" 2>&1 &
app=$!
POLL=${QA_STATS_POLL:-0}
if [ "$POLL" -gt 0 ] && [ "$POLL" -lt "$SECS" ]; then
  sleep $((SECS - POLL))
  end=$(($(date +%s) + POLL))
  while [ "$(date +%s)" -lt "$end" ]; do
    tr -d '\n' <"$W/rt/refrakt/stats.json" 2>/dev/null >>"$OUT/stats.jsonl" && echo >>"$OUT/stats.jsonl"
    sleep 0.25
  done
else
  sleep "$SECS"
fi
cp "$W/rt/refrakt/stats.json" "$OUT/" 2>/dev/null
# newest complete dump (the newest one may still be being written)
last=$(ls -d "$W"/dump/*/ 2>/dev/null | sort | while read -r d; do [ -f "$d/info.json" ] && echo "$d"; done | tail -1)
if [ -n "$last" ]; then
  cp "$last"/* "$OUT/"
  # QA_KEEP_DUMPS=1: keep every dump (OUT/dumps/<n>_f<frame>/) to check temporal stability
  [ "${QA_KEEP_DUMPS:-0}" = 1 ] && mkdir -p "$OUT/dumps" && cp -r "$W"/dump/*/ "$OUT/dumps/"
  echo "ok $OUT"
else
  echo "no dump (mpv log tail:)" >&2
  tail -5 "$W/mpv.log" >&2
  exit 1
fi
