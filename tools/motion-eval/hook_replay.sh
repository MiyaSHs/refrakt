#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Replay an image sequence (a real game clip, e.g. from clip_seq.py) with mpv inside gamescope
# (--backend wayland, refrakt hook) in a hidden kwin_wayland --virtual, muted, and dump one hooked
# frame before/after the effect chain (REFRAKT_GS_DUMP: source + color PPMs).
#
#   hook_replay.sh OUT SEQ_DIR GAMESCOPE HOOK_SO EFFECTS_DIR CHAIN [ENV=VAL ...]
#   e.g. hook_replay.sh /tmp/r-taa ~/.cache/refrakt/motion-eval/seq-orbit \
#          ~/.cache/refrakt/nvof-gs/build/src/gamescope build-hook/gshook/librefrakt_gamescope.so \
#          build-hook/shaders/effects "taa" REFRAKT_MOTION_BACKEND=auto
# env: INI_EXTRA (appended to refrakt.ini, \n escapes, e.g. '[effect.taa]\nclamp_gamma = 1'),
#      FPS (mpv image rate, default 60), DUMP_AT (hooked frame to dump, default 240), SECS (default 40)
set -u
OUT=$1 SEQ=$2 GS=$3 HOOK=$4 FXD=$5 CHAIN=$6
shift 6
rm -rf "$OUT"; mkdir -p "$OUT/dump"
cat > "$OUT/refrakt.ini" <<EOF
; SPDX-License-Identifier: MIT-0
[general]
enabled = true
order = manual
chain = $CHAIN
EOF
[ -n "${INI_EXTRA:-}" ] && printf '%b\n' "$INI_EXTRA" >> "$OUT/refrakt.ini"
unset DISPLAY WAYLAND_DISPLAY
export PULSE_SERVER=unix:/nonexistent SDL_AUDIODRIVER=dummy PIPEWIRE_REMOTE=none
EXTRA="$*" FPS=${FPS:-60} DUMP_AT=${DUMP_AT:-240} SECS=${SECS:-40}
# hidden kwin (own D-Bus session) through the shared helper, which proves its socket is ours
HDSH=$(cd "$(dirname "$0")/../lib" && pwd)/hidden-display.sh
. "$HDSH"
hd_start --no-xwayland --socket refrakt-replay-$$ --log "$OUT/kwin.log" || exit 3
trap hd_stop EXIT
sleep 1
# shellcheck disable=SC2086
env WAYLAND_DISPLAY=$HD_WAYLAND_DISPLAY REFRAKT_GS_HOOK=$HOOK REFRAKT_CONFIG="$OUT/refrakt.ini" REFRAKT_LOG_FILE="$OUT/refrakt.log" \
  REFRAKT_STATS_DIR="$OUT" REFRAKT_EFFECTS_DIR=$FXD REFRAKT_LOG_LEVEL=info \
  REFRAKT_GS_DUMP="$OUT/dump" REFRAKT_GS_DUMP_AT=$DUMP_AT $EXTRA \
  timeout -s INT $SECS "$HDSH" exec -- $GS --backend wayland -w 1920 -h 1080 -W 1920 -H 1080 -- \
  mpv --no-config --no-audio --really-quiet --fs --loop-playlist=inf --mf-fps=$FPS --image-display-duration=0 \
      "mf://$SEQ/*.png" > "$OUT/gamescope.log" 2>&1
echo "gs_exit=$?" >> "$OUT/gamescope.log"
ls "$OUT/dump"
