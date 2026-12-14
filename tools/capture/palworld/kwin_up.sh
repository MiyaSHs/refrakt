#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Start a hidden kwin_wayland --virtual (own D-Bus session, unique socket $1, 1920x1080, Xwayland).
# Prints "<kwin pid> <Xwayland display>".
sock=$1
log=${KWIN_LOG:-$HOME/.cache/refrakt/palworld-scratch/logs}/kwin-$sock.log
mkdir -p "$(dirname "$log")"
# Own config dir (never the user's kwinrc): let Xwayland's XTest (xdotool) through EIS without the
# permission prompt, which cannot be answered in a hidden session.
cfg=${KWIN_CFG:-$HOME/.cache/refrakt/palworld-scratch/xdgconfig}
mkdir -p "$cfg"
printf '[Xwayland]\nXwaylandEisNoPrompt=true\n' > "$cfg/kwinrc"
env -u DISPLAY -u WAYLAND_DISPLAY XDG_CONFIG_HOME="$cfg" KWIN_COMPOSE=O2 setsid nohup dbus-run-session -- \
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
disp=
for _ in $(seq 20); do  # the X sockets show up a little after the EIS socket
  disp=$(ss -xl 2>/dev/null | awk -v i="$ino" '$5 ~ /^\/tmp\/.X11-unix\/X/ && $6 > i {print $6, $5}' | sort -n | head -1 | sed 's#.*/X#:#')
  [ -n "$disp" ] && break
  sleep 0.5
done
echo "$pid $disp"
