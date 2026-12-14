#!/bin/bash
# SPDX-License-Identifier: MIT-0
# usage: make_instance.sh N [N...]
# Game tree + Wine prefix for multi_run.py instance N: hardlink copy of the shared scratch tree (read-only
# content shared), private copies of every file and directory the game writes, own addons/ dir.
set -e
B=$HOME/.cache/refrakt/gmod-scratch; S=$B/GarrysMod
for i in "$@"; do
  D=$B/inst$i; mkdir -p "$D"
  [ -d "$D/GarrysMod" ] || cp -al "$S" "$D/GarrysMod"
  cd "$D/GarrysMod"
  for f in steam_appid.txt chromium.log garrysmod/cl.db garrysmod/sv.db garrysmod/mn.db garrysmod/modelsounds.cache \
           garrysmod/console.log garrysmod/stats.txt garrysmod/GameState.txt garrysmod/demoheader.tmp \
           garrysmod/videoconfig_linux.cfg garrysmod/glshaders.cfg garrysmod/voice_ban.dt garrysmod/clientside_errors.txt; do
    if [ -f "$f" ]; then cp --preserve=all "$f" "$f.t"; mv "$f.t" "$f"; fi
  done
  for d in garrysmod/cfg garrysmod/cache garrysmod/settings garrysmod/maps/graphs garrysmod/materials/vgui/logos \
           garrysmod/data garrysmod/download garrysmod/downloadlists garrysmod/screenshots garrysmod/saves \
           garrysmod/dupes garrysmod/demos GPUCache crashes; do
    if [ -d "$d" ]; then rm -rf "$d.t"; cp -rp "$d" "$d.t"; rm -rf "$d"; mv "$d.t" "$d"; fi
  done
  rm -rf garrysmod/addons; mkdir garrysmod/addons
  [ -d "$D/compatdata" ] || cp -a "$B/compatdata" "$D/compatdata"
  echo "inst$i: shared-link files in data/cfg: $(find garrysmod/data garrysmod/cfg -type f -links +1 | wc -l)"
done
