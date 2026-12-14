#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Wait for a free capture slot, hold it with a sleep; prints slot number into $R/slot.
R=$HOME/.cache/refrakt/cp2077-run
while true; do
  for i in 1; do
    L=$HOME/.cache/refrakt/locks/capture-slot-$i.lock
    if flock -n $L true; then
      setsid flock -n $L sleep 86400 > /dev/null 2>&1 &
      sleep 1
      if kill -0 $! 2>/dev/null; then echo $i > $R/slot; echo $! > $R/slot.pid; echo "slot $i $(date +%T)"; exit 0; fi
    fi
  done
  sleep 20
done
