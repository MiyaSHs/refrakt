#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Launch Garry's Mod (Windows x86-64 build under GE-Proton, no Steam client window) from a
# scratch copy of the game tree, inside a hidden kwin_wayland --virtual, muted, offline.
#   gmod_launch.sh inject|plain MAP [extra game args...]
# Env: KDISP (Xwayland display of the hidden kwin), GM_ROOT (scratch GarrysMod dir),
#      GM_PFX (scratch compatdata dir), GM_REC (recorder root, inject mode), GM_LOG (log dir),
#      REC_EVERY (s, default 0.3; 0 = every presented frame), REFRAKT_BIN (refrakt CLI, default `refrakt`).
#      REFRAKT_RECORD_TRIGGER (optional, clip mode): inherited by the layer as is; the recorder only
#      records while that file exists and does not start with '0'.
. "$(dirname "$0")/../../lib/hidden-display.sh"
set -u
mode=$1; map=$2; shift 2
S=$HOME/.local/share/Steam
GM_ROOT=${GM_ROOT:-$HOME/.cache/refrakt/gmod-scratch/GarrysMod}
GM_PFX=${GM_PFX:-$HOME/.cache/refrakt/gmod-scratch/compatdata}
GM_LOG=${GM_LOG:-$HOME/.cache/refrakt/train-gmod/logs}
PROTON="$S/compatibilitytools.d/GE-Proton11-11-x86_64/proton"
mkdir -p "$GM_PFX" "$GM_LOG"
unset WAYLAND_DISPLAY
export DISPLAY=${KDISP:?KDISP not set}
# never start the real Steam client / browser from inside the game
export PATH=$HOME/.cache/refrakt/proton-run/shim:$PATH
# mute: no Pulse/PipeWire server, Wine audio drivers off, plus -nosound
export PULSE_SERVER=unix:/nonexistent PIPEWIRE_REMOTE=none SDL_AUDIODRIVER=dummy ALSA_CONFIG_PATH=/dev/null
export WINEDLLOVERRIDES="winepulse.drv=d;winealsa.drv=d;mmdevapi=d"
export STEAM_COMPAT_DATA_PATH=$GM_PFX STEAM_COMPAT_CLIENT_INSTALL_PATH=$S
export STEAM_COMPAT_INSTALL_PATH=$GM_ROOT SteamAppId=4000 SteamGameId=4000
export WINEDEBUG=-all DXVK_LOG_LEVEL=none PROTON_LOG=0
export REFRAKT_LOG_FILE=$GM_LOG/layer-$map.log
# never the user's refrakt.ini: their look/effect chain (e.g. CRCGI ~10 ms) must not run in capture
# (frames are copied before effects, but it slows capture and the user's panel would show GMod)
export REFRAKT_CONFIG=${REFRAKT_CAPTURE_CONFIG:-$HOME/.cache/refrakt/train-gmod/capture.ini}
# Background capture: never write the user's $XDG_RUNTIME_DIR/refrakt/{stats,session}.json
# (otherwise the panel would show "Garry's Mod" instead of the game being played).
export REFRAKT_BACKGROUND=1 REFRAKT_STATS_DIR=$HOME/.cache/refrakt/train-gmod/rt
# GMod-only injector build with REFRAKT_INJ_COPY_EXTEND (Source splits the main view over several render
# passes; the stock copy point missed entities drawn after the biggest one). The installed refrakt layer is
# disabled for this process only; GM_LAYER_DIR= (empty) falls back to it.
GM_LAYER_DIR=${GM_LAYER_DIR-$HOME/.cache/refrakt/gmod-layer/manifest}
if [ -n "$GM_LAYER_DIR" ] && [ -f "$GM_LAYER_DIR/VkLayer_refrakt_gmod.json" ]; then
  export REFRAKT_DISABLE=1 REFRAKT_GMODLAYER=1 REFRAKT_INJ_COPY_EXTEND=${REFRAKT_INJ_COPY_EXTEND:-1}
  export VK_ADD_IMPLICIT_LAYER_PATH=$GM_LAYER_DIR
fi
cd "$GM_ROOT/bin/win64"
guard_env  # exits 3 unless DISPLAY is a hidden kwin's Xwayland (never the user's :0)
GAME=("$PROTON" waitforexitandrun "$GM_ROOT/bin/win64/gmod.exe" -game garrysmod -insecure -nosound -noworkshop
      -multirun -windowed -noborder -w 1920 -h 1080 -novid -nojoy -nop4 -condebug -dxlevel 95
      +gamemode sandbox +sv_lan 1 +sv_cheats 1 +maxplayers 1 +mat_antialias 0
      # one scene view per frame: monitor cameras, water reflection/refraction and the 3D skybox all render
      # into the shared depth image, and the injector then often copied one of those views instead of the main one
      +cl_drawmonitors 0 +r_waterdrawreflection 0 +r_waterdrawrefraction 0 +r_3dsky 0
      +map "$map" "$@")
case $mode in
  inject) exec "${REFRAKT_BIN:-refrakt}" inject --record "${GM_REC:?}" --record-every "${REC_EVERY:-0.3}" -- "${GAME[@]}" ;;
  plain)  exec "${GAME[@]}" ;;
esac
