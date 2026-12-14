#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Stop instance unit refrakt-gmod-iN right after its current session ends (the next "shots N (total" line in
# its run log), so the multi_run supervisor restarts it with a fresh environment / code without losing shots.
#   restart_after_session.sh N RUN_LOG      e.g. restart_after_session.sh 1 ~/.cache/refrakt/train-gmod/logs/run-i1.log
n=$1; log=$2
pat='^[0-9:]{8} [a-z_0-9]+ shots [0-9]+ \(total'
base=$(grep -cE "$pat" "$log")
until [ "$(grep -cE "$pat" "$log")" -gt "$base" ]; do sleep 5; done
systemctl --user stop "refrakt-gmod-i$n"
echo "$(date +%T) stopped i$n after: $(grep -E 'shots [0-9]+ \(total' "$log" | tail -n 1)"
