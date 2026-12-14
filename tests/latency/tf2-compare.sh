#!/bin/bash
# SPDX-License-Identifier: MIT-0
# TF2 (native Linux, -vulkan = DXVK-native) offline: stock vs injector vs post
# mode, same map and camera (ctf_2fort, spectator spawn, no bots, HUD off,
# fps_max 0 = GPU-bound), interleaved rounds, in a hidden kwin_wayland --virtual
# (Xwayland). One game machine-wide: every launch holds
# $XDG_RUNTIME_DIR/refrakt-game.lock (flock) and needs >= 3 GB free VRAM. Muted (-nosound + no audio server). Restores tf/cfg/config.cfg and
# its Steam Cloud copy (TF2 rewrites both on quit).
#
# usage: tf2-compare.sh -b BUILD -g GAMESCOPE [-r ROUNDS] [-t SECS] [-o OUT] [-c "cfg ..."]
# configs: inj-off (layer pass-through = stock), inj-auto / inj-limiter (effects
#   off), post-off / post-preset (gamescope --backend wayland -f + hook,
#   refrakt_present_log; layer pass-through in the game for the frame log).
#   Frame timing: REFRAKT_LL_LOG. Analyse with tf2_compare.py OUT.
set -u
BUILD="" GS="" ROUNDS=2 SECS=30 OUT="$PWD/tf2-compare" WARM=${WARM:-75}
CFGS="inj-off inj-auto inj-limiter post-off post-preset"
while getopts "b:g:r:t:o:c:" o; do
  case $o in b) BUILD=$OPTARG ;; g) GS=$OPTARG ;; r) ROUNDS=$OPTARG ;; t) SECS=$OPTARG ;;
             o) OUT=$OPTARG ;; c) CFGS=$OPTARG ;; *) exit 2 ;; esac
done
[ -n "$BUILD" ] && [ -x "$GS" ] || { echo "usage: $0 -b BUILD -g GAMESCOPE" >&2; exit 2; }
BUILD=$(realpath "$BUILD")
HERE=${REFRAKT_SRC:-$(cd "$(dirname "$0")/../.." && pwd)}
HDSH=$HERE/tools/lib/hidden-display.sh  # `"$HDSH" exec -- CMD`: refuses unless the env is a hidden display
G="$HOME/.local/share/Steam/steamapps/common/Team Fortress 2"
SLR="$HOME/.local/share/Steam/steamapps/common/SteamLinuxRuntime_sniper/_v2-entry-point"
CLOUD=$(ls -d "$HOME"/.local/share/Steam/userdata/*/440/remote/cfg/config.cfg 2>/dev/null | head -1)
mkdir -p "$OUT/layer" "$OUT/cfgbak"
OUT=$(realpath "$OUT")
cp "$BUILD/layer/VkLayer_refrakt_dev.json" "$OUT/layer/"
cp -p "$G/tf/cfg/config.cfg" "$OUT/cfgbak/config.cfg"
[ -n "$CLOUD" ] && cp -p "$CLOUD" "$OUT/cfgbak/cloud.cfg"
printf '[general]\nenabled = false\nchain =\nlow_latency = off\n' >"$OUT/off.ini"
printf '[general]\nenabled = false\nchain =\nlow_latency = auto\n' >"$OUT/auto.ini"
printf '[general]\nenabled = false\nchain =\nlow_latency = limiter\n' >"$OUT/limiter.ini"
printf '[general]\nenabled = true\norder = auto\nchain = color_grade, sharpen, vignette\n[effect.sharpen]\nstrength = 0.5\n' >"$OUT/preset.ini"
RCON_PW=$(od -An -N12 -tx1 /dev/urandom | tr -d " \n")  # fresh per run, never a fixed password
( umask 077; echo "$RCON_PW" >"$OUT/rcon.pw" )
xids() { journalctl -k -b 2>/dev/null | grep -c "NVRM: Xid"; }
X0=$(xids)
sock=rk-tf2lat-$$
read -r kpid disp < <(KWIN_LOG=$OUT bash "$HERE/tools/capture/gmod/kwin_up.sh" $sock)
[ -n "$disp" ] || { echo "kwin did not come up" >&2; kill "$kpid" 2>/dev/null; exit 1; }
echo "kwin $kpid display $disp"
killgame() {
  for p in $(pgrep -f -- "-port 27046"); do kill -KILL "$p" 2>/dev/null; done
  [ -n "${gpid:-}" ] && kill -KILL "$gpid" 2>/dev/null
}
cleanup() {
  killgame
  kill -- -"$kpid" 2>/dev/null
  cp -p "$OUT/cfgbak/config.cfg" "$G/tf/cfg/config.cfg"
  [ -n "$CLOUD" ] && cp -p "$OUT/cfgbak/cloud.cfg" "$CLOUD"
}
trap cleanup EXIT
rc() { TF2_RCON_PASSWORD_FILE="$OUT/rcon.pw" TF2_RCON_PORT=27046 timeout 20 python3 "$HERE/tools/capture/rcon.py" "$@"; }
game=("$SLR" --verb=waitforexitandrun -- "$G/tf.sh" -game tf -steam -insecure -vulkan -novid -nojoy -nosound
      -windowed -w 1920 -h 1080 -port 27046 -usercon +ip 127.0.0.1 +rcon_password "$RCON_PW" +sv_lan 1
      +sv_cheats 1 +mat_antialias 0 +fps_max 0 +mat_vsync 0 +cl_drawhud 0 +r_drawviewmodel 0 +map ctf_2fort)
cfgs=($CFGS)
n=${#cfgs[@]}
for rd in $(seq "$ROUNDS"); do
  for k in $(seq 0 $((n - 1))); do
    c=${cfgs[$(( (k + rd - 1) % n ))]}
    base="$OUT/$c.r$rd"
    mkdir -p "$base.mh"
    echo "== $(date +%T) $c round $rd"
    env=(PULSE_SERVER=unix:/nonexistent PIPEWIRE_REMOTE=none SDL_AUDIODRIVER=dummy ALSA_CONFIG_PATH=/dev/null
         SteamAppId=440 PATH="$HOME/.cache/refrakt/proton-run/shim:$PATH"
         MANGOHUD=1 MANGOHUD_CONFIG="no_display,output_folder=$base.mh,log_interval=0,autostart_log=$WARM,log_duration=$SECS")
    # frame timing comes from the refrakt layer's REFRAKT_LL_LOG (MangoHud's log
    # stayed empty inside the Steam Runtime container): stock and post configs
    # load it pass-through (low_latency = off, effects off; measured to cost
    # nothing with the test app)
    case $c in
      inj-*) li=${c#inj-} ;;
      *) li=off ;;
    esac
    env+=(REFRAKT=1 REFRAKT_MODE=injector VK_ADD_IMPLICIT_LAYER_PATH="$OUT/layer"
          REFRAKT_CONFIG="$OUT/$li.ini" REFRAKT_LOG_FILE="$base.layer.log"
          REFRAKT_STATS_DIR="$OUT/rt" REFRAKT_LL_LOG="$base.frames.csv")
    # one game machine-wide (flock), and >= 3 GB VRAM free before launching
    lock="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/refrakt-game.lock"
    # the script holds the lock on fd 9 (queued with -w like the other agents'
    # launchers) for one round of back-to-back games, so a round is not
    # interleaved with other agents' games; the game's processes get fd 9 closed
    [ "${held:-0}" = 1 ] || exec 9>"$lock"
    while [ "${held:-0}" != 1 ]; do
      echo "waiting for the game lock"; flock -w 3600 9 || { echo "lock timeout" >&2; exit 8; }
      free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
      [ "${free_mb:-0}" -ge 3072 ] && { held=1; break; }
      echo "waiting: VRAM free ${free_mb:-?} MB < 3 GB"; flock -u 9; sleep 30
    done
    (
      cd "$G" || exit 1
      case $c in
        post-*) ini=off; [ "$c" = post-preset ] && ini=preset
                exec env -u DISPLAY WAYLAND_DISPLAY="$sock" REFRAKT_GS_HOOK="$BUILD/gshook/librefrakt_gamescope.so" \
                  REFRAKT_CONFIG="$OUT/$ini.ini" REFRAKT_STATS_DIR="$OUT/rt" gamescope_refrakt_present_log=1 \
                  gamescope_refrakt_output_gbm=1 PULSE_SERVER=unix:/nonexistent SDL_AUDIODRIVER=dummy \
                  "$HDSH" exec -- nice -n 5 "$GS" --backend wayland -f -W 1920 -H 1080 -w 1920 -h 1080 -- \
                  env -u REFRAKT_GS_HOOK -u REFRAKT_CONFIG "${env[@]}" "${game[@]}" ;;
        *) exec env -u WAYLAND_DISPLAY DISPLAY="$disp" "${env[@]}" "$HDSH" exec -- nice -n 5 "${game[@]}" ;;
      esac
    ) >"$base.game.out" 2>"$base.gs.log" 9>&- &
    gpid=$!
    t0=$(date +%s)
    # wait for the listen server, then park the camera; MangoHud logs [WARM, WARM + SECS] s
    for _ in $(seq 90); do sleep 2; rc "status" 2>/dev/null | grep -q "ctf_2fort" && break; done
    rc "hidepanel all" "jointeam spectator" "@sleep2" "hidepanel all" "spec_mode 6" "cl_drawhud 0" "fps_max 0" >/dev/null 2>&1
    echo "ready after $(( $(date +%s) - t0 )) s" >"$base.ready"
    while [ $(( $(date +%s) - t0 )) -lt "$WARM" ]; do sleep 1; done
    date +%s%N >"$base.window.start"
    sleep "$SECS"
    date +%s%N >"$base.window.end"
    sleep 4  # MangoHud writes its log at the end of log_duration
    killgame
    wait "$gpid" 2>/dev/null
    sleep 3
    if [ "$(xids)" != "$X0" ]; then echo "Xid: stopping" >&2; exit 9; fi
  done
  exec 9>&-; held=0  # release the game lock after the round
done
echo "== done"
