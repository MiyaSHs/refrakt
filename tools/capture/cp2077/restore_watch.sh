#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Restore the user's saves + settings whenever our Cyberpunk session ends, however it ends (quit, crash,
# guard kill, session.sh kill): waits until no process carries REFRAKT_CONFIG=$R/refrakt.ini for 20 s,
# then runs session.sh restore BACKUP and session.sh verify (logged to $R/logs/restore.log).
#   setsid restore_watch.sh BACKUP &      (start right after session.sh game; it must not carry that env)
HERE=$(cd "$(dirname "$0")" && pwd)
R=${R:-$HOME/.cache/refrakt/cp2077-run}
B=${1:?backup dir}
TAG="REFRAKT_CONFIG=$R/refrakt.ini"
ours() {
  for p in /proc/[0-9]*; do
    [ "$p" = "/proc/$$" ] && continue
    tr '\0' '\n' < "$p/environ" 2>/dev/null | grep -qx "$TAG" && return 0
  done
  return 1
}
gone=0
while [ $gone -lt 2 ]; do
  if ours; then gone=0; else gone=$((gone + 1)); fi
  sleep 10
done
{
  echo "$(date '+%F %T') game gone: restoring from $B"
  R=$R bash "$HERE/session.sh" restore "$B"
  echo "verify (empty = identical):"
  R=$R bash "$HERE/session.sh" verify "$B"
  echo "$(date '+%F %T') restore done"
} >> "$R/logs/restore.log" 2>&1
