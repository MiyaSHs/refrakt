#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Own refraktd for Vulkan-side soaks, restarted every EVERY s with the next model
# (what `refrakt depth-model` + restart does). Never touches the user's unit:
# own socket, --no-dlss5-agent. Stops after DUR s.
# usage: depthd_rotate.sh REFRAKTD SOCKET LOGDIR DUR [EVERY]
set -u
D=$1 SOCK=$2 LOG=$3 DUR=$4 EVERY=${5:-300}
MODELS=(depth-anything-v2-small refrakt-depth-v6 refrakt-depth-tf2-v0)
mkdir -p "$LOG"
end=$(( $(date +%s) + DUR ))
i=0 pid=
trap '[ -n "$pid" ] && kill $pid 2>/dev/null; wait $pid 2>/dev/null; exit 0' TERM INT EXIT
while [ "$(date +%s)" -lt "$end" ]; do
  m=${MODELS[$((i % ${#MODELS[@]}))]}
  echo "$(date +%T) start $m" >>"$LOG/rotate.log"
  nice -n 10 "$D" --no-dlss5-agent --socket "$SOCK" --model "$m" -v >>"$LOG/refraktd.log" 2>&1 &
  pid=$!
  echo "$(date +%T) pid $pid" >>"$LOG/rotate.log"
  s=0
  while [ $s -lt "$EVERY" ] && [ "$(date +%s)" -lt "$end" ] && kill -0 $pid 2>/dev/null; do sleep 1; s=$((s + 1)); done
  kill $pid 2>/dev/null
  wait $pid 2>/dev/null
  echo "$(date +%T) stopped $m (exit $?)" >>"$LOG/rotate.log"
  pid=
  i=$((i + 1))
done
