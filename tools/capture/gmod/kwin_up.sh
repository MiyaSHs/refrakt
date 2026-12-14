#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Start a hidden kwin_wayland --virtual (own D-Bus session, unique socket $1, 1920x1080, Xwayland).
# Prints "<kwin pid> <Xwayland display>".
sock=$1
log=${KWIN_LOG:-$HOME/.cache/refrakt/train-gmod/logs}/kwin-$sock.log
mkdir -p "$(dirname "$log")"
env -u DISPLAY -u WAYLAND_DISPLAY KWIN_COMPOSE=O2 setsid nohup dbus-run-session -- \
  kwin_wayland --virtual --xwayland --no-lockscreen --no-global-shortcuts --width 1920 --height 1080 \
  --socket "$sock" > "$log" 2>&1 &
pid=
for _ in $(seq 40); do
  sleep 0.5
  pid=$(pgrep -f -n "^kwin_wayland --virtual .*--socket $sock\$")
  [ -n "$pid" ] || continue
  ino=$(ss -xl 2>/dev/null | awk -v s="kwin-xwayland-eis-socket.$pid" '$5 ~ s {print $6}')
  [ -n "$ino" ] && break
done
disp=$(ss -xl 2>/dev/null | awk -v i="$ino" '$5 ~ /^\/tmp\/.X11-unix\/X/ && $6 > i {print $6, $5}' | sort -n | head -1 | sed 's#.*/X#:#')
echo "$pid $disp"
