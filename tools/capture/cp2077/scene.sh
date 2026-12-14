#!/bin/bash
# SPDX-License-Identifier: MIT-0
# One capture scene: mark start, drive.py auto MODE SECS, mark end, screenshot, ingest (background).
#   scene.sh SCENE MODE SECS [SEED] [K=V ...]     tags (indoor=1 tod=night weather=rain ...) go to meta
# float32 depth (float16 terraced smooth surfaces); raw dumps are kept (--keep-raw) until the batch is verified.
# Refuses to start while guard.py has written $R/STOP or $R/PAUSE (exit 3 / 4).
HERE=$(cd "$(dirname "$0")" && pwd)
export R=${R:-$HOME/.cache/refrakt/cp2077-run} REC=${REC:-$HOME/.cache/refrakt/cp2077-rec}
export INGEST_ARGS=${INGEST_ARGS:---depth-dtype float32 --min-dt 0.9 --dup-thresh 0.02 --dup-window 8}
[ -f "$R/STOP" ] && { echo "STOP: $(cat "$R/STOP")"; exit 3; }
[ -f "$R/PAUSE" ] && { echo "PAUSE: $(cat "$R/PAUSE")"; exit 4; }
scene=$1 mode=$2 secs=$3 seed=${4:-$RANDOM}
shift 4 2>/dev/null || shift $#
python3 "$HERE/drive.py" mark "$scene" start shot="$mode" "$@"
python3 "$HERE/drive.py" auto "$mode" "$secs" "$seed"
python3 "$HERE/drive.py" mark "$scene" end
python3 "$HERE/drive.py" shot "end-$scene"
# raw dumps stay until the batch is verified (then: find "$REC"/<session> -name "*.raw" -delete)
( flock "$R/ingest.lock" python3 "$HERE/ingest_scenes.py" --keep-raw >> "$R/logs/ingest.log" 2>&1 & )
