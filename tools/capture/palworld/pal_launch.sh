#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Launch Palworld (UE5, D3D12 -> vkd3d-proton, GE-Proton11-11) without the Steam client window,
# from a scratch COPY of its Proton prefix (the user's saves are never opened), inside a hidden
# kwin_wayland --virtual, muted.
#   pal_launch.sh inject|plain [extra game args...]
# Env: KDISP (Xwayland display of the hidden kwin), PAL_PFX (scratch compatdata dir),
#      PAL_REC (recorder root, inject mode), PAL_LOG (log dir), REC_EVERY (s, default 0.5).
. "$(dirname "$0")/../../lib/hidden-display.sh"
set -u
mode=$1; shift
S=$HOME/.local/share/Steam
G=$S/steamapps/common/Palworld
PAL_PFX=${PAL_PFX:-$HOME/.cache/refrakt/palworld-scratch/compatdata}
PAL_LOG=${PAL_LOG:-$HOME/.cache/refrakt/palworld-scratch/logs}
PROTON="$S/compatibilitytools.d/GE-Proton11-11-x86_64/proton"
mkdir -p "$PAL_LOG"
unset WAYLAND_DISPLAY
export DISPLAY=${KDISP:?KDISP not set}
export PATH=$HOME/.cache/refrakt/proton-run/shim:$PATH   # never start the real Steam client / browser
# mute: no Pulse/PipeWire server, Wine audio drivers off, plus -nosound
export PULSE_SERVER=unix:/nonexistent PIPEWIRE_REMOTE=none SDL_AUDIODRIVER=dummy ALSA_CONFIG_PATH=/dev/null
export WINEDLLOVERRIDES="winepulse.drv=d;winealsa.drv=d;mmdevapi=d"
export STEAM_COMPAT_DATA_PATH=$PAL_PFX STEAM_COMPAT_CLIENT_INSTALL_PATH=$S
export STEAM_COMPAT_INSTALL_PATH=$G SteamAppId=1623730 SteamGameId=1623730
export WINEDEBUG=-all VKD3D_DEBUG=none PROTON_LOG=0
export REFRAKT_LOG_FILE=$PAL_LOG/layer.log
cd "$G/Pal/Binaries/Win64"
guard_env  # exits 3 unless DISPLAY is a hidden kwin's Xwayland (never the user's :0)
GAME=("$PROTON" waitforexitandrun "$G/Pal/Binaries/Win64/Palworld-Win64-Shipping.exe" -nosound -windowed
      -ResX=1920 -ResY=1080 "$@")
case $mode in
  inject) exec refrakt inject --record "${PAL_REC:?}" --record-every "${REC_EVERY:-0.5}" -- "${GAME[@]}" ;;
  plain)  exec "${GAME[@]}" ;;
esac
