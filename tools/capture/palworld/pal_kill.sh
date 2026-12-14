#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Stop only our scratch Palworld: wineserver -k on the scratch prefix, then SIGKILL any process whose
# environment points STEAM_COMPAT_DATA_PATH at it.
PAL_PFX=${PAL_PFX:-$HOME/.cache/refrakt/palworld-scratch/compatdata}
WINEPREFIX=$PAL_PFX/pfx timeout 10 \
  $HOME/.local/share/Steam/compatibilitytools.d/GE-Proton11-11-x86_64/files/bin/wineserver -k 2>/dev/null
sleep 1
for p in /proc/[0-9]*; do
  if { tr '\0' '\n' < "$p/environ"; } 2>/dev/null | grep -qx "STEAM_COMPAT_DATA_PATH=$PAL_PFX"; then
    pid=${p#/proc/}; [ "$pid" != $$ ] && kill -9 "$pid" 2>/dev/null
  fi
done
true
