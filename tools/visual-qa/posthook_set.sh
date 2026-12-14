#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Runs tools/visual-qa/posthook.sh for every (frame, ini) pair, one at a time, and
# converts the dumps to PNG: OUT/<ini>/<frame>.png (after) + OUT/source/<frame>.png.
# Stops at the first Xid (posthook.sh exit 9).
# usage: posthook_set.sh BUILD OUT "dataset/id ..." INI...
set -u
BUILD=$1 OUT=$2 FRAMES=$3
shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$HOME/.cache/refrakt/datasets
mkdir -p "$OUT/source"
for ini in "$@"; do
  name=$(basename "$ini" .ini)
  mkdir -p "$OUT/$name"
  for fr in $FRAMES; do
    id=${fr#*/}
    run=$OUT/runs/$name-$id
    "$HERE/posthook.sh" -b "$BUILD" -s ${SECS:-9} -g ${GEOM:-1920x1080} -a ${DUMP_AT:-240} "$DATA/$fr.png" "$ini" "$run"
    rc=$?
    if [ $rc = 9 ]; then echo "XID: stopped at $name $fr" >&2; exit 9; fi
    if [ -f "$run/after.ppm" ]; then
      /usr/bin/python3 "$HERE/ppm16.py" "$run/after.ppm" "$OUT/$name/$id.png"
      /usr/bin/python3 "$HERE/ppm16.py" "$run/before.ppm" "$OUT/source/$id.png"
    else
      echo "no dump: $name $fr" >&2
    fi
  done
done
