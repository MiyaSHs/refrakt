#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Start a hidden kwin_wayland --virtual (own D-Bus session, unique socket $1, 1920x1080, Xwayland)
# through tools/lib/hidden-display.sh, which proves the Xwayland display belongs to that kwin.
# Prints "<pid> <Xwayland display>" (pid = process-group leader: stop with kill -- -<pid>).
# On any doubt it prints nothing and exits 3 (2026-12-14: a game was started on the user's desktop
# through the old inode filter of the GMod copy of this script).
. "$(dirname "$0")/../../lib/hidden-display.sh"
sock=$1
log=${KWIN_LOG:-$HOME/.cache/refrakt/palworld-scratch/logs}/kwin-$sock.log
mkdir -p "$(dirname "$log")"
# Own config dir (never the user's kwinrc): let Xwayland's XTest (xdotool) through EIS without the
# permission prompt, which cannot be answered in a hidden session.
cfg=${KWIN_CFG:-$HOME/.cache/refrakt/palworld-scratch/xdgconfig}
hd_start --socket "$sock" --log "$log" --kwin-config "$cfg" --setenv KWIN_COMPOSE=O2 || exit 3
echo "$HD_PID $HD_DISPLAY"
