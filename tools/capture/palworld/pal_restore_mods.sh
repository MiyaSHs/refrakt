#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Undo what Palworld's built-in mod manager does to the game folder when the game is started outside
# Steam (it deactivates every workshop mod and deletes the installed copies):
#   1. Mods/ back from the pre-capture backup (rsync --delete),
#   2. every file listed in the backed-up ManagedMods/*/InstallManifest.json that lives outside Mods/
#      (the pak mods under Pal/Content/Paks) copied back from the Steam workshop content folder.
#   pal_restore_mods.sh BACKUP_DIR      (BACKUP_DIR/Mods-gamedir = copy of <game>/Mods)
set -eu
B=${1:?backup dir}
S=$HOME/.local/share/Steam
G=$S/steamapps/common/Palworld
W=$S/steamapps/workshop/content/1623730
rsync -a --delete "$B/Mods-gamedir/" "$G/Mods/"
for m in "$B"/Mods-gamedir/ManagedMods/*/InstallManifest.json; do
  id=$(jq -r .WorkshopId "$m")
  jq -r '.Files[] | select(startswith("Mods/") | not)' "$m" | while read -r f; do
    src=$(find "$W/$id" -type f -name "$(basename "$f")" | head -1)
    [ -n "$src" ] || { echo "missing in workshop $id: $f"; continue; }
    mkdir -p "$G/$(dirname "$f")"
    cp -p "$src" "$G/$f"
    echo "restored $f"
  done
done
diff -rq "$B/Mods-gamedir" "$G/Mods" && echo "Mods/ identical to backup"
