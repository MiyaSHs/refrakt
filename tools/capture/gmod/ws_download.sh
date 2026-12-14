#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Download Garry's Mod workshop items anonymously with steamcmd into a scratch dir
# (never the user's Steam library). Batches of 10, retried; skips items already present.
#   ws_download.sh IDS_FILE [STEAMCMD_DIR] [INSTALL_DIR]
# IDS_FILE is your own list: one workshop item id per line. Only download items whose licence
# allows your use; nothing downloaded here is redistributed by refrakt.
ids=$1
SC=${2:-$HOME/.cache/refrakt/steamcmd}
DST=${3:-$HOME/.cache/refrakt/gmod-ws}
C=$DST/steamapps/workshop/content/4000
mkdir -p "$DST"
for pass in 1 2 3; do
  todo=()
  while read -r id; do
    [ -z "$id" ] && continue
    if [ -z "$(ls -A "$C/$id" 2>/dev/null)" ]; then todo+=("$id"); fi
  done < "$ids"
  echo "pass $pass: ${#todo[@]} to fetch $(date +%T)"
  [ ${#todo[@]} = 0 ] && break
  for ((i = 0; i < ${#todo[@]}; i += 10)); do
    args=()
    for id in "${todo[@]:i:10}"; do args+=(+workshop_download_item 4000 "$id" validate); done
    "$SC/steamcmd.sh" +force_install_dir "$DST" +login anonymous "${args[@]}" +quit 2>&1 \
      | grep -E 'Success|ERROR|Timeout|Failure'
  done
done
du -sh "$C"; ls "$C" | wc -l
