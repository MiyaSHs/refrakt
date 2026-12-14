#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Hidden display for refrakt tooling (bash twin of hidden_display.py, which does the checks).
# Every graphical launch goes through this: never the user's session (WAYLAND_DISPLAY=wayland-1 /
# DISPLAY=:0). Incident 2026-12-14: a slow kwin + an empty inode filter put a game on :0.
#
# Source it:
#   . "$ROOT/tools/lib/hidden-display.sh"
#   hd_start [--width W --height H --no-xwayland --socket NAME --runtime-dir DIR --kwin-config DIR
#             --log FILE --timeout S --nice N --backend kwin|gamescope] || exit 3
#        -> HD_PID (process-group leader), HD_WAYLAND_DISPLAY, HD_DISPLAY (:N or empty), HD_RUNTIME_DIR, HD_LOG
#           (each proven to belong to the compositor it started; refuses :0/:1/wayland-0/wayland-1, the
#           caller's original DISPLAY/WAYLAND_DISPLAY, stale sockets and anything not its own child's)
#   hd_use [--x11-only]   export DISPLAY / WAYLAND_DISPLAY / XDG_RUNTIME_DIR of the hidden display
#   guard_env             right before exec'ing a game/app: exits 3 if DISPLAY / WAYLAND_DISPLAY could
#                         reach the user's session (not owned by a hidden compositor)
#   hd_stop               stop the compositor (process group, TERM then KILL)
# Or run it:
#   hidden-display.sh start [ARGS]       prints the HD_* assignments (eval them)
#   hidden-display.sh guard              exit 3 if the current env is not hidden
#   hidden-display.sh exec -- CMD ...    guard the current env, then exec CMD (use inside `env ... `)
#   hidden-display.sh verify --pid P [--display :N] [--wayland NAME] [--runtime-dir DIR]
#   hidden-display.sh stop PID
HD_LIB_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HD_PY=${HD_PYTHON:-python3}
# The caller's original session values, once per process tree (children inherit them).
export HD_ORIG_DISPLAY="${HD_ORIG_DISPLAY-${DISPLAY:-}}"
export HD_ORIG_WAYLAND_DISPLAY="${HD_ORIG_WAYLAND_DISPLAY-${WAYLAND_DISPLAY:-}}"

_hd() { "$HD_PY" -I "$HD_LIB_DIR/hidden_display.py" "$@"; }

hd_start() {
  local out
  HD_PID= HD_WAYLAND_DISPLAY= HD_DISPLAY= HD_RUNTIME_DIR= HD_LOG=
  out=$(_hd start --format sh "$@") || { echo "hidden-display: no hidden display (see above)" >&2; return 3; }
  eval "$out"
  [ -n "$HD_PID" ] || return 3
  export HD_PID HD_WAYLAND_DISPLAY HD_DISPLAY HD_RUNTIME_DIR HD_LOG
}

hd_use() {
  [ -n "${HD_PID:-}" ] || { echo "hidden-display: hd_use before hd_start" >&2; return 3; }
  unset WAYLAND_SOCKET
  if [ -n "$HD_WAYLAND_DISPLAY" ] && [ "${1:-}" != --x11-only ]; then
    export WAYLAND_DISPLAY=$HD_WAYLAND_DISPLAY
  else
    unset WAYLAND_DISPLAY
  fi
  if [ -n "$HD_DISPLAY" ]; then export DISPLAY=$HD_DISPLAY; else unset DISPLAY; fi
  export XDG_RUNTIME_DIR=$HD_RUNTIME_DIR
}

hd_stop() {
  [ -n "${HD_PID:-}" ] && _hd stop "$HD_PID"
  HD_PID=
}

# Fast checks in bash, then the ownership check in Python (missing python3 = refused too).
guard_env() {
  local d=${DISPLAY:-} n own
  if [ -n "$d" ]; then
    n=${d#unix}; n=${n#:}; n=${n%%.*}
    for own in ${REFRAKT_USER_DISPLAYS:-} :0 :1; do  # the caller's original value: checked in Python
      own=${own#unix}; own=${own#:}; own=${own%%.*}
      if [ "$n" = "$own" ]; then
        echo "hidden-display: REFUSED: DISPLAY=$d is the user's session display" >&2; exit 3
      fi
    done
  fi
  case ${WAYLAND_DISPLAY:-} in
    wayland-0|wayland-1|*/wayland-0|*/wayland-1)
      echo "hidden-display: REFUSED: WAYLAND_DISPLAY=$WAYLAND_DISPLAY is the user's session socket" >&2; exit 3 ;;
  esac
  _hd guard || { echo "hidden-display: REFUSED: not launching (environment above)" >&2; exit 3; }
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  set -u
  case ${1:-} in
    start|verify|stop|guard) exec "$HD_PY" -I "$HD_LIB_DIR/hidden_display.py" "$@" ;;
    exec) shift; [ "${1:-}" = -- ] && shift
          [ $# -gt 0 ] || { echo "usage: $0 exec -- CMD ..." >&2; exit 2; }
          guard_env; exec "$@" ;;
    *) sed -n '3,25p' "$0" >&2; exit 2 ;;
  esac
fi
