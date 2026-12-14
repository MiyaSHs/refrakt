#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Unattended capture loop for an in-game Palworld session: travel in chunks, one scene (split key)
# per SEG_SECS, a low-res screenshot per chunk for checking on progress. Stops at END (date -d string).
#   pal_session.sh PREFIX FIRST_SEG END [SEG_SECS]     e.g. pal_session.sh seg 2 15:36 360
D=$(dirname "$0")
prefix=$1; n=$2; end=$(date -d "$3" +%s); seg=${4:-360}
shots=${SHOTS:-$HOME/.cache/refrakt/palworld-scratch/shots}
mkdir -p "$shots"
while [ "$(date +%s)" -lt "$end" ]; do
  name=$(printf '%s%02d' "$prefix" "$n")
  python3 "$D/pal_drive.py" mark "$name" start
  t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt "$seg" ] && [ "$(date +%s)" -lt "$end" ]; do
    python3 "$D/pal_drive.py" travel 120 "$RANDOM"
    "$D/pal_ui.sh" shot "$shots/$name-$(date +%H%M%S).png" 30
  done
  python3 "$D/pal_drive.py" mark "$name" end
  n=$((n + 1))
done
