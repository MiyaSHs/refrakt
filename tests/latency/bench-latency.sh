#!/usr/bin/env bash
# SPDX-License-Identifier: MIT-0
# Latency bench: direct vs nested gamescope (vs nested gamescope + refrakt),
# all inside a headless nested KWin (kwin_wayland --virtual) so nothing ever
# appears on the user's monitor. Nested runs load the refrakt layer into
# gamescope with the latency probe (REFRAKT_PROBE_OUT) so the report splits
# app present -> gamescope present -> displayed (see docs/gamescope-latency.md).
# Each config runs twice: "fifo" (free-running FIFO app) and "wp" (app waits
# for its previous frame to be displayed = max frame latency 1).
#
# Usage: bench-latency.sh --app PATH [--frames N] [--out DIR] [--with-refrakt]
#                         [--width W] [--height H] [--layer-json FILE]
#                         [--gamescope-args "ARGS"]
set -euo pipefail

app="" frames=600 out="$PWD/refrakt-latency" with_refrakt=0 w=1920 h=1080
layer_json="${REFRAKT_LAYER_JSON:-}" gs_extra=""
while (($#)); do
  case $1 in
    --app) app=$2; shift ;;
    --frames) frames=$2; shift ;;
    --out) out=$2; shift ;;
    --with-refrakt) with_refrakt=1 ;;
    --width) w=$2; shift ;;
    --height) h=$2; shift ;;
    --layer-json) layer_json=$2; shift ;;
    --gamescope-args) gs_extra=$2; shift ;;
    -h|--help) sed -n '3,14p' "$0"; exit 0 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
  shift
done
[[ -x $app ]] || { echo "app not executable: $app" >&2; exit 2; }
for t in kwin_wayland gamescope python3; do
  command -v "$t" >/dev/null || { echo "$t not found" >&2; exit 2; }
done
here=$(cd "$(dirname "$0")" && pwd)
app=$(realpath "$app")
mkdir -p "$out"
out=$(realpath "$out")
rm -f "$out"/*.csv

# Build-tree layer manifest (has the probe); next to the app in a meson build dir.
if [[ -z $layer_json ]]; then
  cand="$(dirname "$app")/../../layer/VkLayer_refrakt_dev.json"
  [[ -f $cand ]] && layer_json=$(realpath "$cand")
fi
layer_env=""
if [[ -n $layer_json ]]; then
  mkdir -p "$out/layer" "$out/xdg"
  cp "$layer_json" "$out/layer/"
  # empty XDG_DATA_HOME: don't also pick up an installed refrakt (or Steam) layer
  layer_env="VK_ADD_IMPLICIT_LAYER_PATH=$out/layer XDG_DATA_HOME=$out/xdg"
else
  echo "note: no build-tree layer manifest; nested runs report app timings only" >&2
fi
printf '[general]\nenabled = false\nchain =\n' >"$out/refrakt-off.ini"
printf '[general]\nenabled = true\norder = auto\nchain = sharpen, vignette\n' >"$out/refrakt-on.ini"

# Direct run: native Wayland via SDL3 if the app was built with it, else XCB.
direct_args=""
if ! "$app" --features 2>/dev/null | grep -qw sdl; then
  echo "note: app built without SDL3; direct run uses Xwayland (its present-wait is not display time)" >&2
else
  direct_args="--sdl"
fi

# Script run as the "session" of the headless KWin; inherits its
# WAYLAND_DISPLAY / DISPLAY (Xwayland).
inner="$out/inner.sh"
cat >"$inner" <<INNER
#!/usr/bin/env bash
set -u
exec >"$out/inner.log" 2>&1
clean=(env -u REFRAKT -u REFRAKT_MODE -u VK_ADD_IMPLICIT_LAYER_PATH -u VK_LOADER_LAYERS_ENABLE
       -u REFRAKT_PROBE_OUT -u REFRAKT_CONFIG)
tmo=\$(( $frames / 30 + 30 ))
sleep 2  # let Xwayland come up
direct() {  # name, app args...
  local n=\$1; shift
  echo "== \$n"
  SDL_VIDEODRIVER=wayland timeout -s KILL \$tmo "\${clean[@]}" "$app" --frames $frames \\
    --out "$out/\$n.app.csv" --width $w --height $h "\$@"
}
nested() {  # name, layer mode (none|off|post), app args...
  local n=\$1 mode=\$2; shift 2
  echo "== \$n"
  local le=()
  if [ \$mode != none ]; then
    le=(REFRAKT=1 REFRAKT_MODE=\$mode $layer_env REFRAKT_PROBE_OUT="$out/\$n.probe.csv"
        REFRAKT_CONFIG="$out/refrakt-\$([ \$mode = post ] && echo on || echo off).ini")
  fi
  # -f: fullscreen so the gamescope swapchain matches -W/-H (probe reads 1:1).
  # No -r: with -r gamescope's vblank timer is not phase-locked to the parent.
  env "\${le[@]}" SDL_VIDEODRIVER=wayland gamescope --backend sdl -f -W $w -H $h -w $w -h $h $gs_extra -- \\
    "\${clean[@]}" "$app" --frames $frames --out "$out/\$n.app.csv" --width $w --height $h "\$@" &
  local pid=\$!
  for i in \$(seq \$(( tmo * 2 ))); do [ -s "$out/\$n.app.csv" ] && break; sleep 0.5; done
  sleep 0.5
  kill -TERM \$pid 2>/dev/null; sleep 1; kill -KILL \$pid 2>/dev/null  # never SIGINT gamescope
  wait \$pid 2>/dev/null
}
direct direct-wp $direct_args --wait-prev
direct direct-fifo $direct_args
nested nested-wp off --wait-prev
nested nested-fifo off
if [ $with_refrakt = 1 ]; then
  nested refrakt-wp post --wait-prev
  nested refrakt-fifo post
fi
echo "== done"
INNER
chmod +x "$inner"

sock="refrakt-bench-$$"
# Hidden kwin (own D-Bus session, never the real Plasma session) through the shared helper, which
# proves its Wayland socket + Xwayland display; the bench script then runs as its client (kwin 6.8
# does not start --exit-with-session scripts).
HDSH=$here/../../tools/lib/hidden-display.sh
. "$HDSH"
echo "running headless bench in $out (log: $out/inner.log, kwin: $out/kwin.log)"
hd_start --socket "$sock" --width "$w" --height "$h" --log "$out/kwin.log" \
  --setenv KWIN_COMPOSE=O2 --setenv QT_QPA_PLATFORM=offscreen || exit 3
trap hd_stop EXIT
env -u REFRAKT -u REFRAKT_MODE WAYLAND_DISPLAY="$HD_WAYLAND_DISPLAY" DISPLAY="$HD_DISPLAY" \
  timeout -s KILL $(( frames / 5 + 180 )) "$HDSH" exec -- bash "$inner" || true

args=()
for n in direct-wp nested-wp refrakt-wp direct-fifo nested-fifo refrakt-fifo; do
  [[ -s $out/$n.app.csv ]] || continue
  p=""; [[ -s $out/$n.probe.csv ]] && p=",$out/$n.probe.csv"
  args+=("$n=$out/$n.app.csv$p")
done
((${#args[@]})) || { echo "no results, see $out/inner.log and $out/kwin.log" >&2; exit 1; }
python3 "$here/analyze_probe.py" "${args[@]}" | tee "$out/summary.txt"
