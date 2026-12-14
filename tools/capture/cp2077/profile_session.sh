#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Engine-profile session for Cyberpunk 2077 (REDengine pre-UI grab, G-buffer layout, docs/engine-profiles.md):
# save backup + verify, hidden kwin (own socket, display ownership checked), the game muted under the
# machine-wide game lock in its own memory scope, with a development layer (LAYER_PATH), the HUD as the
# user has it (KEEP_HUD=1), a restore watcher (saves / settings restored + verified however the game ends)
# and the safety guard.
#   profile_session.sh start NAME    -> $R/NAME/{game.log,trace-*.txt,spv/,dump/,rec/}; prints the backup dir
#   profile_session.sh stop          kill the game (restore watcher restores) and the kwin
# Env: R (default ~/.cache/refrakt/red-run), LAYER_PATH (default $R/layer), MEM (scope MemoryMax, default 14G),
#      REFRAKT_* passed through (trace / dump / record settings: see the defaults below).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
export R=${R:-$HOME/.cache/refrakt/red-run}
export KWIN_SOCK=${KWIN_SOCK:-rfx-red-$$}
case ${1:-} in
start)
  name=${2:?name}; RUN=$R/$name
  mkdir -p "$RUN/spv" "$RUN/dump" "$RUN/rec" "$R/logs"
  avail=$(free -g | awk '/^Mem:/ {print $7}')
  vfree=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  echo "RAM available ${avail} GB, VRAM free ${vfree} MB"
  [ "$avail" -ge 14 ] || { echo "not enough RAM (game ~8 GB + 6 GB reserve)"; exit 3; }
  [ "$vfree" -ge 9000 ] || { echo "not enough VRAM (game ~6 GB + 3 GB reserve)"; exit 3; }
  B=${BACKUP:-}  # a fresh backup made just before (BACKUP=dir) is reused when it still verifies
  [ -n "$B" ] || B=$(bash "$HERE/session.sh" backup) || exit 5
  echo "$B" > "$RUN/backup"
  [ -z "$(bash "$HERE/session.sh" verify "$B")" ] || { echo "backup does not verify"; exit 5; }
  echo "backup $B"
  bash "$HERE/session.sh" kwin
  # proven by tools/lib/hidden-display.sh (hd_start in session.sh kwin); guard_env checks again at exec
  disp=$(cat "$R/display" 2>/dev/null)
  [ -n "$disp" ] || { bash "$HERE/session.sh" kill all; exit 2; }
  echo "hidden display $disp"
  export BACKUP=$B KEEP_HUD=1 LAYER_PATH=${LAYER_PATH:-$R/layer}
  export REFRAKT_ENGINE_TRACE=${REFRAKT_ENGINE_TRACE:-$RUN/trace-%p.txt}
  export REFRAKT_ENGINE_TRACE_AT=${REFRAKT_ENGINE_TRACE_AT:-1800} REFRAKT_ENGINE_TRACE_EVERY=${REFRAKT_ENGINE_TRACE_EVERY:-1800}
  export REFRAKT_ENGINE_TRACE_FRAMES=${REFRAKT_ENGINE_TRACE_FRAMES:-2}
  export REFRAKT_SHADER_DUMP=${REFRAKT_SHADER_DUMP:-$RUN/spv} REFRAKT_INJ_DEBUG=${REFRAKT_INJ_DEBUG:-1}
  export REFRAKT_DUMP=${REFRAKT_DUMP:-$RUN/dump} REFRAKT_DUMP_EVERY=${REFRAKT_DUMP_EVERY:-600} REFRAKT_DUMP_MAX=${REFRAKT_DUMP_MAX:-40}
  export REFRAKT_RECORD_GBUFFER=${REFRAKT_RECORD_GBUFFER:-1}
  # vkd3d must pass real SPIR-V (no cached module identifiers) or shader rules / dumps see nothing
  export VKD3D_DISABLE_EXTENSIONS=${VKD3D_DISABLE_EXTENSIONS:-VK_EXT_shader_module_identifier}
  [ -f "$R/refrakt.ini" ] || printf '[general]\nenabled = true\norder = manual\nchain = fog_depth\n' > "$R/refrakt.ini"
  # other agents take the game lock in short bursts: retry the launch itself (75 = lock busy) for up to 30 min
  (
    for _ in $(seq 36000); do
      flock -n -o -E 75 "$XDG_RUNTIME_DIR/refrakt-game.lock" systemd-run --user --scope -q -p MemoryMax="${MEM:-14G}" \
        choom -n 900 -- nice -n 10 bash "$HERE/session.sh" game "$RUN/rec" "${REC_EVERY:-5}" > "$RUN/game.log" 2>&1
      [ $? = 75 ] || exit 0
      sleep 0.05
    done
  ) &
  for _ in $(seq 1900); do  # wait for the game process before the watchers start
    pgrep -f 'Cyberpunk2077.exe' > /dev/null && break
    sleep 1
  done
  pgrep -f 'Cyberpunk2077.exe' > /dev/null || { echo "game did not start"; bash "$HERE/session.sh" kill all; exit 6; }
  sleep 10
  # restore watcher + guard: started after the game so they see it; they do not carry REFRAKT_CONFIG
  env -u REFRAKT_CONFIG setsid bash "$HERE/restore_watch.sh" "$B" > /dev/null 2>&1 < /dev/null &
  env -u REFRAKT_CONFIG setsid python3 "$HERE/guard.py" --min-free-gb 50 --min-vram-mb 2000 > /dev/null 2>&1 < /dev/null &
  echo "game started (log $RUN/game.log); restore watcher + guard running"
  ;;
stop)
  bash "$HERE/session.sh" kill all
  ;;
*) sed -n 3,11p "$0" ;;
esac
