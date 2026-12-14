#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Tiny UI helper for the hidden kwin's Xwayland (KDISP): screenshot / click / key into the Palworld window.
#   pal_ui.sh shot OUT.png [scale%]   pal_ui.sh click X Y   pal_ui.sh key KEY...   pal_ui.sh type TEXT
. "$(dirname "$0")/../../lib/hidden-display.sh"
unset WAYLAND_DISPLAY
export DISPLAY=${KDISP:?KDISP not set}
guard_env  # never click / type into the user's session
win=$(xdotool search --name '^Pal ' | head -1)
case $1 in
  shot)  import -window "$win" -resize "${3:-50}%" "$2" ;;
  click) xdotool mousemove --window "$win" "$2" "$3" sleep 0.15 click 1 ;;
  key)   shift; for k in "$@"; do xdotool key --window "$win" "$k"; sleep 0.3; done ;;
  type)  xdotool type --delay 80 "$2" ;;
esac
