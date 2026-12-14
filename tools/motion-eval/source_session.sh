#!/bin/bash
# SPDX-License-Identifier: MIT-0
# One short, muted, offline Source game session in a hidden kwin (tools/lib/hidden-display.sh) with a
# dev refrakt layer in injector mode, driven over RCON (listen server, -usercon). For the Source jitter /
# motion-vector work (docs/injector.md "Camera jitter"): records a camera pan every frame and/or dumps.
#
#   source_session.sh tf2|gmod OUT LAYER_SO SCRIPT [KEY=VALUE env ...]
#
# OUT: run dir (layer.log, rec/, dump/, game.out). LAYER_SO: libVkLayer_refrakt.so to load (copied).
# SCRIPT: file of lines run in order: `rc <console commands...>` (RCON, `@sleepN` allowed),
#   `sleep N`, `rec on|off` (REFRAKT_RECORD_TRIGGER), `dump TAG` (REFRAKT_DUMP request),
#   `toggle NAME 0|1` (writes $OUT/NAME, e.g. for REFRAKT_JITTER_TOGGLE=$OUT/jit),
#   `config FILE` (copies FILE to $OUT/refrakt.ini; pass REFRAKT_CONFIG=$OUT/refrakt.ini, CONFIG0 = initial).
#   `snap NAME` (copies the layer stats.json to $OUT/stats_NAME.json).
#   `write FILE TEXT` (writes TEXT to FILE).
# CONFIG0=FILE in the environment of this script seeds $OUT/refrakt.ini before the launch.
# Extra KEY=VALUE pairs go into the game's environment (REFRAKT_CONFIG=..., REFRAKT_CAMERA=1, ...).
# GMod runs from the scratch tree $GM_ROOT (default ~/.cache/refrakt/gmod-scratch/GarrysMod) under
# GE-Proton; TF2 runs natively (-vulkan, Steam Linux Runtime). TF2 rewrites tf/cfg/config.cfg and its
# Steam Cloud copy on quit: both are backed up and restored, verified by sha256 (exit 5 on mismatch).
# Wrap the call in `flock -n -o $XDG_RUNTIME_DIR/refrakt-game.lock` (one game machine-wide); needs >= 3 GB
# free VRAM (checked here).
set -u
GAME=$1 OUT=$2 SO=$3 SCRIPT=$4; shift 4
HERE=${REFRAKT_SRC:-$(cd "$(dirname "$0")/../.." && pwd)}
. "$HERE/tools/lib/hidden-display.sh"
S=$HOME/.local/share/Steam
mkdir -p "$OUT/rec" "$OUT/dump" "$OUT/layer" "$OUT/rt" "$OUT/cfgbak"
OUT=$(realpath "$OUT")
free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
[ "${free_mb:-0}" -ge 3072 ] || { echo "VRAM free ${free_mb:-?} MB < 3 GB" >&2; exit 4; }
cp "$SO" "$OUT/layer/libVkLayer_refrakt.so"
[ -n "${CONFIG0:-}" ] && cp "$CONFIG0" "$OUT/refrakt.ini"
cat >"$OUT/layer/VkLayer_refrakt_gmod.json" <<EOF
{
  "file_format_version": "1.2.0",
  "layer": {
    "name": "VK_LAYER_REFRAKT_gmod",
    "type": "GLOBAL",
    "library_path": "$OUT/layer/libVkLayer_refrakt.so",
    "api_version": "1.4.0",
    "implementation_version": "1",
    "description": "refrakt source-session test build",
    "functions": {"vkNegotiateLoaderLayerInterfaceVersion": "vkNegotiateLoaderLayerInterfaceVersion"},
    "enable_environment": {"REFRAKT_GMODLAYER": "1"},
    "disable_environment": {"REFRAKT_GMODLAYER_DISABLE": "1"}
  }
}
EOF
PORT=27051
echo refraktsj >"$OUT/rcon.pw"
rc() { TF2_RCON_PASSWORD_FILE="$OUT/rcon.pw" TF2_RCON_PORT=$PORT timeout 20 python3 "$HERE/tools/capture/rcon.py" "$@"; }

TFG="$S/steamapps/common/Team Fortress 2"
CLOUD=$(ls -d "$S"/userdata/*/440/remote/cfg/config.cfg 2>/dev/null | head -1)
restore_tf2() {
  [ "$GAME" = tf2 ] || return 0
  cp -p "$OUT/cfgbak/config.cfg" "$TFG/tf/cfg/config.cfg"
  [ -n "$CLOUD" ] && cp -p "$OUT/cfgbak/cloud.cfg" "$CLOUD"
  rm -f "$TFG/tf/cfg/refrakt_sj.cfg"
  local a b
  a=$(sha256sum <"$TFG/tf/cfg/config.cfg"); b=$(cat "$OUT/cfgbak/config.sha")
  [ "$a" = "$b" ] || { echo "config.cfg restore MISMATCH" >&2; return 5; }
  if [ -n "$CLOUD" ]; then
    a=$(sha256sum <"$CLOUD"); b=$(cat "$OUT/cfgbak/cloud.sha")
    [ "$a" = "$b" ] || { echo "cloud config.cfg restore MISMATCH" >&2; return 5; }
  fi
  echo "tf2 config.cfg + cloud copy restored (sha256 ok)"
}
if [ "$GAME" = tf2 ]; then
  cp -p "$TFG/tf/cfg/config.cfg" "$OUT/cfgbak/config.cfg"
  sha256sum <"$TFG/tf/cfg/config.cfg" >"$OUT/cfgbak/config.sha"
  if [ -n "$CLOUD" ]; then cp -p "$CLOUD" "$OUT/cfgbak/cloud.cfg"; sha256sum <"$CLOUD" >"$OUT/cfgbak/cloud.sha"; fi
  # client-side join (the start MOTD / class menus are client panels)
  printf 'hidepanel all\njointeam red\njoinclass soldier\nmp_waitingforplayers_cancel 1\nhidepanel all\n' \
    >"$TFG/tf/cfg/refrakt_sj.cfg"
fi

gpid=
killgame() {
  for p in $(pgrep -f -- "-port $PORT"); do kill -KILL "$p" 2>/dev/null; done
  [ -n "$gpid" ] && kill -KILL "$gpid" 2>/dev/null
  pkill -KILL -f "tf_linux64.*-port $PORT" 2>/dev/null
}
cleanup() {
  killgame
  sleep 2
  if [ "$GAME" = gmod ]; then
    WINEPREFIX="${GM_PFX:-$HOME/.cache/refrakt/gmod-scratch/compatdata}/pfx" timeout 10 \
      "$S/compatibilitytools.d/GE-Proton11-11-x86_64/files/bin/wineserver" -k 2>/dev/null
  fi
  hd_stop
  restore_tf2
}
trap cleanup EXIT

hd_start --socket "rfx-sj-$$" --log "$OUT/kwin.log" --setenv KWIN_COMPOSE=O2 || exit 3
[ -n "$HD_DISPLAY" ] || { echo "no Xwayland display" >&2; exit 3; }
echo "hidden kwin $HD_PID display $HD_DISPLAY"

ENV=(PULSE_SERVER=unix:/nonexistent PIPEWIRE_REMOTE=none SDL_AUDIODRIVER=dummy ALSA_CONFIG_PATH=/dev/null
     PATH="$HOME/.cache/refrakt/proton-run/shim:$PATH"
     REFRAKT=1 REFRAKT_DISABLE=1 REFRAKT_GMODLAYER=1 REFRAKT_MODE=injector VK_ADD_IMPLICIT_LAYER_PATH="$OUT/layer"
     REFRAKT_LOG_FILE="$OUT/layer.log" REFRAKT_BACKGROUND=1 REFRAKT_STATS_DIR="$OUT/rt"
     REFRAKT_RECORD_TRIGGER="$OUT/rec.on" REFRAKT_DUMP="$OUT/dump" "$@")
case $GAME in
  tf2)
    CMD=("$S/steamapps/common/SteamLinuxRuntime_sniper/_v2-entry-point" --verb=waitforexitandrun --
         "$TFG/tf.sh" -game tf -steam -insecure -vulkan -novid -nojoy -nosound -windowed -w 1920 -h 1080
         -port $PORT -usercon +ip 127.0.0.1 +rcon_password refraktsj +sv_lan 1 +sv_cheats 1 +mat_antialias 0
         +fps_max 120 +mat_vsync 0 +map ctf_2fort)
    ENV+=(SteamAppId=440)
    cd "$TFG" || exit 1 ;;
  gmod)
    GM_ROOT=${GM_ROOT:-$HOME/.cache/refrakt/gmod-scratch/GarrysMod}
    GM_PFX=${GM_PFX:-$HOME/.cache/refrakt/gmod-scratch/compatdata}
    ENV+=(WINEDLLOVERRIDES="winepulse.drv=d;winealsa.drv=d;mmdevapi=d" STEAM_COMPAT_DATA_PATH="$GM_PFX"
          STEAM_COMPAT_CLIENT_INSTALL_PATH="$S" STEAM_COMPAT_INSTALL_PATH="$GM_ROOT" SteamAppId=4000 SteamGameId=4000
          WINEDEBUG=-all DXVK_LOG_LEVEL=none PROTON_LOG=0)
    CMD=("$S/compatibilitytools.d/GE-Proton11-11-x86_64/proton" waitforexitandrun "$GM_ROOT/bin/win64/gmod.exe"
         -game garrysmod -insecure -nosound -noworkshop -multirun -windowed -noborder -w 1920 -h 1080 -novid -nojoy
         -nop4 -condebug -dxlevel 95 -port $PORT -usercon +ip 127.0.0.1 +rcon_password refraktsj
         +gamemode sandbox +sv_lan 1 +sv_cheats 1 +maxplayers 2 +mat_antialias 0 +fps_max 120
         +map "${GM_MAP:-gm_construct}")
    cd "$GM_ROOT/bin/win64" || exit 1 ;;
  *) echo "game: tf2|gmod" >&2; exit 2 ;;
esac
env -u WAYLAND_DISPLAY DISPLAY="$HD_DISPLAY" "${ENV[@]}" \
  "$HERE/tools/lib/hidden-display.sh" exec -- nice -n 5 "${CMD[@]}" >"$OUT/game.out" 2>&1 &
gpid=$!
t0=$(date +%s)
for _ in $(seq 120); do
  sleep 2
  kill -0 $gpid 2>/dev/null || { echo "game exited early" >&2; exit 6; }
  rc status 2>/dev/null | grep -q "map" && break
done
echo "server up after $(( $(date +%s) - t0 )) s"
sleep 8
[ "$GAME" = tf2 ] && rc "exec refrakt_sj" "@sleep3" "exec refrakt_sj" >/dev/null 2>&1
while read -r op args; do
  case $op in
    ''|'#'*) ;;
    rc) eval "rc $args" ;;
    sleep) sleep "$args" ;;
    rec) [ "$args" = on ] && echo 1 >"$OUT/rec.on" || rm -f "$OUT/rec.on" ;;
    dump) echo "$args" >"$OUT/dump/request" ;;
    toggle) set -- $args; echo "$2" >"$OUT/$1" ;;
    config) cp "$args" "$OUT/refrakt.ini" ;;  # live chain switch (REFRAKT_CONFIG=$OUT/refrakt.ini)
    snap) cp "$OUT/rt/stats.json" "$OUT/stats_$args.json" 2>/dev/null ;;  # GPU ms of the running chain
    write) set -- $args; f=$1; shift; echo "$*" >"$f" ;;  # write FILE TEXT (e.g. a GMod data/ file a test Lua polls)
  esac
done <"$SCRIPT"
pactl list sink-inputs 2>/dev/null | grep -i -E "tf_linux|hl2|gmod|wine" && echo "WARNING: audio stream seen" >&2
echo "session done"
