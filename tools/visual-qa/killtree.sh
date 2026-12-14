#!/bin/sh
# SPDX-License-Identifier: MIT-0
# killtree.sh PATTERN : SIGKILL every process whose cmdline matches PATTERN plus all descendants.
for root in $(pgrep -f "$1"); do
  pids=$(pstree -p "$root" | grep -o '([0-9]*)' | tr -d '()')
  [ -n "$pids" ] && kill -KILL $pids 2>/dev/null
done
true
