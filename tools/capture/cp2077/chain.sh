#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Run several capture steps in a row at the current location (no save loads), stopping on STOP/PAUSE:
#   chain.sh "skip 4" "scene watson-kabuki walk 300 indoor=0 tod=night weather=clear" "skip 8" ...
# step kinds: skip H (drive.py skiptime H), scene ARGS (scene.sh SCENE MODE SECS SEED TAGS... with a
# random seed inserted), key K.. (drive.py key), wait S.
HERE=$(cd "$(dirname "$0")" && pwd)
export R=${R:-$HOME/.cache/refrakt/cp2077-run} REC=${REC:-$HOME/.cache/refrakt/cp2077-rec}
for step in "$@"; do
  [ -f "$R/STOP" ] && { echo "STOP"; exit 3; }
  while [ -f "$R/PAUSE" ]; do echo "PAUSE: $(cat "$R/PAUSE")"; sleep 30; done
  set -- $step
  kind=$1; shift
  echo "$(date +%T) $kind $*"
  case $kind in
    skip) python3 "$HERE/drive.py" skiptime "$1" ;;
    scene) name=$1 mode=$2 secs=$3; shift 3; bash "$HERE/scene.sh" "$name" "$mode" "$secs" "$RANDOM" "$@" ;;
    key) python3 "$HERE/drive.py" key "$@" ;;
    wait) sleep "$1" ;;
  esac
done
echo "$(date +%T) chain done"
