#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Start a hidden kwin_wayland --virtual (own D-Bus session, unique socket $1, 1920x1080, Xwayland)
# through tools/lib/hidden-display.sh, which proves the Xwayland display belongs to that kwin.
# Prints "<pid> <Xwayland display>" (pid = process-group leader: stop with kill -- -<pid>).
# On any doubt (slow kwin, no X socket, a display of the user's session) it prints nothing and exits 3
# (2026-12-14: the old inode filter here once handed out the user's :0).
. "$(dirname "$0")/../../lib/hidden-display.sh"
sock=$1
log=${KWIN_LOG:-$HOME/.cache/refrakt/train-gmod/logs}/kwin-$sock.log
mkdir -p "$(dirname "$log")"
hd_start --socket "$sock" --log "$log" --setenv KWIN_COMPOSE=O2 || exit 3
echo "$HD_PID $HD_DISPLAY"
