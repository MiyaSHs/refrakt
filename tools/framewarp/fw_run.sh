#!/bin/bash
# SPDX-License-Identifier: MIT-0
# One complete, locked Frame Warp test session in Cyberpunk 2077 (hidden kwin, muted, capped scope, saves restored).
#   flock -n -o "$XDG_RUNTIME_DIR/refrakt-game.lock" tools/framewarp/fw_run.sh
# The machine-wide game lock is held by flock for the whole run, cleanup included. Use -o: without it the lock fd is
# inherited by the background guards, and a guard that outlives the run keeps the lock (happened 10:04-10:12).
# Env: R (run dir), FW_WINEDEBUG (e.g. +seh), FW_MAX_RUN_S (game time before cleanup, default 480).
set -u
R=${R:-$HOME/.cache/refrakt/framewarp/run}
export R
T=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$R"
# Snapshot of the helper scripts for this run: editing them while a run is going must not change what runs (on
# 2026-12-14 an edit landed while cleanup was invoking the session script and bash executed a half-written file).
cp "$T/framewarp/cp2077_session.sh" "$R/cp2077_session.sh"; cp "$T/framewarp/fw_guard.sh" "$R/fw_guard.sh"
FW=$R/cp2077_session.sh
CAP=$T/capture/cp2077
export CAP
BIN="$HOME/.local/share/Steam/steamapps/common/Cyberpunk 2077/bin/x64"
QA=${REFRAKT_QA_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/refrakt/qa}/framewarp
mkdir -p "$R/logs" "$QA"
note() { echo "$(date +%T) $*" | tee -a "$R/logs/run.log"; }
drive() { R=$R python3 "$CAP/drive.py" "$@" >> "$R/logs/drive.log" 2>&1; }

# Game processes by argv[0] (a Wine game process carries its exe path there). Not by comm: Cyberpunk renames its main
# thread to "GameThread", which changes the process comm. Not pgrep -f: that also matches shells whose command text
# contains the name.
game_pids() {  # $1 = regex for the exe name
  local p a
  for p in /proc/[0-9]*; do
    a=$(tr '\0' '\n' 2>/dev/null < "$p/cmdline" | head -1)
    [[ "$a" =~ $1$ ]] && echo "${p#/proc/}"
  done
}
# --- pre-checks ---------------------------------------------------------------------------------------------------
if [ -n "$(game_pids '(Cyberpunk2077|gmod|hl2|Palworld-Win64-Shipping|GGST-Win64-Shipping)\.exe')" ]; then
  note "another game process is running: not launching"; exit 3
fi
vram_free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
note "pre-check: VRAM free ${vram_free} MB, MemAvailable ${avail} MB"
[ "$vram_free" -ge 3072 ] || { note "VRAM free below 3 GB: not launching"; exit 3; }
[ "$avail" -ge 12288 ] || { note "MemAvailable below 12 GB: not launching"; exit 3; }

# --- setup ------------------------------------------------------------------------------------------------------------
B=$("$CAP/session.sh" backup); echo "$B" > "$R/backup.txt"; note "backup $B"
[ -z "$("$CAP/session.sh" verify "$B")" ] || { note "backup verify differs: abort"; exit 4; }
FW_LATEWARP=$HOME/.cache/refrakt/nvidia-byo/nvngx_latewarp.dll "$FW" install >> "$R/logs/run.log" 2>&1 || { note "install refused"; exit 4; }
"$FW" settings "$B" >> "$R/logs/run.log" 2>&1
rm -f "$R/display"; "$FW" kwin >> "$R/logs/run.log" 2>&1
for _ in $(seq 60); do [ -s "$R/display" ] && break; sleep 1; done
note "kwin display $(cat "$R/display" 2>/dev/null)"
rm -f "$R/STOP" "$R/guard.quit"
setsid "$R/fw_guard.sh" > "$R/logs/fw_guard.out" 2>&1 & echo $! > "$R/fwguard.pid"
setsid bash -c 'cd "$1" && exec python3 guard.py --min-vram-mb 500' _ "$CAP" > "$R/logs/guard.out" 2>&1 & echo $! > "$R/guard.pid"
FW_WINEDEBUG=${FW_WINEDEBUG:--all} setsid "$FW" game > "$R/logs/game.out" 2>&1 &
note "game launched (WINEDEBUG=${FW_WINEDEBUG:--all})"
start=$(date +%s)
alive() { [ -n "$(game_pids 'Cyberpunk2077\.exe')" ]; }
elapsed() { echo $(( $(date +%s) - start )); }
log_has() { grep -q -E "$1" "$BIN/ReShade.log" 2>/dev/null; }

# --- check the environment of the real game process once it exists ----------------------------------------------
for _ in $(seq 90); do alive && break; sleep 2; done
for p in $(game_pids 'Cyberpunk2077\.exe'); do
  note "game pid $p env: $(tr '\0' '\n' < /proc/$p/environ | grep -E '^(DISPLAY|WAYLAND_DISPLAY|PULSE_SERVER|SDL_AUDIODRIVER|PIPEWIRE_REMOTE)=' | tr '\n' ' ') cgroup $(cut -d/ -f5- /proc/$p/cgroup)"
done
note "sink-inputs: [$(pactl list short sink-inputs | tr '\n' ';')]"

# --- run: menu -> Continue -> gameplay -> pans with warp on/off -------------------------------------------------------
MAX=${FW_MAX_RUN_S:-480}
phase=menu
while [ "$(elapsed)" -lt "$MAX" ] && [ ! -e "$R/STOP" ]; do
  if ! alive; then note "game process gone at $(elapsed) s"; break; fi
  ls "$HOME/.local/share/Steam/steamapps/compatdata/1091500/pfx/drive_c/users/steamuser/AppData/Local/REDEngine/ReportQueue/" \
    | grep -q "$(date +%Y%m%d)-1" && { note "REDEngine crash/hang dump written at $(elapsed) s"; break; }
  case $phase in
  menu)
    if log_has "Frame Warp (on|off):" && [ "$(elapsed)" -gt 75 ]; then
      drive shot fw-menu; cp "$R/shots/fw-menu.png" "$QA/$(date +%H%M%S)-menu.png" 2>/dev/null
      drive click ${FW_CONTINUE_XY:-261 432}; sleep 3; drive shot fw-after-continue
      cp "$R/shots/fw-after-continue.png" "$QA/$(date +%H%M%S)-after-continue.png" 2>/dev/null
      note "clicked Continue (the menu cursor follows relative motion; Return alone left the game in the main menu in runs 6-8)"; phase=load
    fi ;;
  load)
    if [ "${FW_LOAD_MODE:-tap}" = wait ]; then
      # no input while the recap plays; one space after 45 s, then watch
      for i in 1 2 3 4 5 6 7 8 9; do sleep 5; drive shot "fw-load-$i"; done
      drive key space; for i in 10 11 12 13; do sleep 4; drive shot "fw-load-$i"; done
    else
      for i in 1 2 3 4 5 6 7 8; do drive waitload 1; drive shot "fw-load-$i"; done
    fi
    drive shot fw-loaded; cp "$R/shots/fw-loaded.png" "$QA/$(date +%H%M%S)-loaded.png" 2>/dev/null
    note "load done (or gave up)"; phase=pan ;;
  pan)
    for i in 1 2 3; do drive look 600 0 30; drive look -600 0 30; done
    drive shot fw-pan-on; cp "$R/shots/fw-pan-on.png" "$QA/$(date +%H%M%S)-pan-warp-on.png" 2>/dev/null
    drive key F10; sleep 1
    for i in 1 2; do drive look 600 0 30; drive look -600 0 30; done
    drive shot fw-pan-off; cp "$R/shots/fw-pan-off.png" "$QA/$(date +%H%M%S)-pan-warp-off.png" 2>/dev/null
    drive key F10; sleep 1
    for i in 1 2; do drive look 400 0 20; drive look -400 0 20; done
    note "pans done"; [ -n "${FW_SERIES:-}" ] && phase=series || phase=wait ;;
  series)
    # In-game self-test (fork: framewarp-selftest.go "frames radians"): for each turn, a screenshot while it warps and
    # FW_DUMPS dumps of one warp each (the game's frame and the warped one, same frame) copied out before the next.
    for t in ${FW_SERIES}; do
      printf '%s %s\n' "${FW_SELFTEST_FRAMES:-4000}" "$t" > "$BIN/framewarp-selftest.go"
      for _ in $(seq 20); do [ -e "$BIN/framewarp-selftest.go" ] || break; sleep 0.5; done
      note "self-test turn $t started"; sleep 1
      drive shot "fw-st-$t"; cp "$R/shots/fw-st-$t.png" "$QA/$(date +%H%M%S)-selftest-$t-screen.png" 2>/dev/null
      for k in $(seq "${FW_DUMPS:-3}"); do
        touch "$BIN/framewarp-dump.on"
        for _ in $(seq 30); do [ -e "$BIN/framewarp-dump.on" ] || break; sleep 0.5; done
        sleep 1; mkdir -p "$R/frames/$t-$k"; cp "$BIN"/framewarp-dump-* "$R/frames/$t-$k/" 2>/dev/null
        note "dump $t-$k: $(ls "$R/frames/$t-$k" | wc -l) files"
        drive look 300 0 10; sleep 1
      done
      sleep 8
    done
    note "series done"; phase=wait ;;
  wait)
    log_has "NGX 15\) created|create feature failed|not usable here" && { note "NGX outcome logged"; sleep 10; break; } ;;
  esac
  sleep 3
done
note "run ends at $(elapsed) s (phase $phase)"

# --- cleanup (lock still held) -----------------------------------------------------------------------------------------
cp "$BIN/ReShade.log" "$R/logs/ReShade.log" 2>/dev/null
mkdir -p "$R/ngx-logs"; cp -r "$BIN/framewarp-ngx-logs/." "$R/ngx-logs/" 2>/dev/null
"$FW" kill >> "$R/logs/run.log" 2>&1; touch "$R/guard.quit"; kill "$(cat "$R/guard.pid")" 2>/dev/null
# any guard of this run still alive (found by its R= environment), whatever pid was recorded
for p in /proc/[0-9]*; do
  [ "${p#/proc/}" = "$$" ] && continue
  if tr '\0' '\n' 2>/dev/null < "$p/environ" | grep -qx "R=$R" && tr '\0' ' ' 2>/dev/null < "$p/cmdline" | grep -q -E "guard\.py|fw_guard\.sh"; then
    kill "${p#/proc/}" 2>/dev/null
  fi
done
for _ in $(seq 20); do alive || break; sleep 1; done
"$FW" uninstall >> "$R/logs/run.log" 2>&1
RQ=$HOME/.local/share/Steam/steamapps/compatdata/1091500/pfx/drive_c/users/steamuser/AppData/Local/REDEngine/ReportQueue
mkdir -p "$R/dumps"; for d in "$RQ"/Cyberpunk2077-$(date +%Y%m%d)-*; do [ -d "$d" ] && mv "$d" "$R/dumps/"; done
"$CAP/session.sh" restore "$B" >> "$R/logs/run.log" 2>&1
diff=$("$CAP/session.sh" verify "$B"); [ -z "$diff" ] && note "restore verified identical" || note "RESTORE DIFFERS: $diff"
kill -- -"$(cat "$R/kwin.pid")" 2>/dev/null
note "cleanup done; sink-inputs now: [$(pactl list short sink-inputs | tr '\n' ';')]"
