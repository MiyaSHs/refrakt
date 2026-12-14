#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Stop only our scratch GMod: wineserver -k on the scratch prefix, then SIGKILL any process whose
# environment points STEAM_COMPAT_DATA_PATH at it.
GM_PFX=${GM_PFX:-$HOME/.cache/refrakt/gmod-scratch/compatdata}
WINEPREFIX=$GM_PFX/pfx timeout 10 \
  $HOME/.local/share/Steam/compatibilitytools.d/GE-Proton11-11-x86_64/files/bin/wineserver -k 2>/dev/null
sleep 1
for p in /proc/[0-9]*; do
  if { tr '\0' '\n' < "$p/environ"; } 2>/dev/null | grep -qx "STEAM_COMPAT_DATA_PATH=$GM_PFX"; then
    pid=${p#/proc/}; [ "$pid" != $$ ] && kill -9 "$pid" 2>/dev/null
  fi
done
true
