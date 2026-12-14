#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Hidden post-mode (gamescope hook) test: kwin_wayland --virtual (never the real
# session) -> patched gamescope --backend wayland with a build-tree
# librefrakt_gamescope.so -> mpv playing MEDIA (video or still image, looped).
# Own XDG_RUNTIME_DIR / XDG_CONFIG_HOME and own refraktd (CUDA EP, v6), muted
# (no audio output at all). Stops at once and exits 9 on a new Xid in the kernel log.
#
# usage: tools/visual-qa/posthook.sh -b BUILD [-s SECS] [-g WxH] [-a DUMP_AT] MEDIA INI OUTDIR
#   INI    refrakt.ini for the run (chain, effect params, [depth] ...)
#   env:   NODEPTH=1 (no refraktd), GS_ENV="VAR=x ..." extra env for gamescope,
#          DEPTH_MODEL=path.onnx (default refrakt-depth-v6.onnx), REFRAKTD=path (daemon binary),
#          CYCLE_INIS="a.ini b.ini ..." + CYCLE_EVERY=N: every N s the run's refrakt.ini is
#          replaced by the next one (round robin), like the panel writing it (hot reload)
# Output: OUTDIR/{before.ppm,after.ppm,stats.json,stats.jsonl,gamescope.log,refraktd.log}
set -u
BUILD="" SECS=12 GEOM=1280x720 DUMP_AT=400
while getopts "b:s:g:a:" o; do
  case $o in b) BUILD=$OPTARG ;; s) SECS=$OPTARG ;; g) GEOM=$OPTARG ;; a) DUMP_AT=$OPTARG ;; *) exit 2 ;; esac
done
shift $((OPTIND - 1))
[ $# -eq 3 ] && [ -n "$BUILD" ] || { echo "usage: $0 -b BUILD [-s SECS] [-g WxH] [-a N] MEDIA INI OUTDIR" >&2; exit 2; }
MEDIA=$1 INI=$2 OUT=$3
GS=${GS:-$HOME/.local/lib/refrakt/gamescope/bin/gamescope}  # env GS= overrides (test builds)
W=$(mktemp -d "${TMPDIR:-/tmp}/refrakt-posthook.XXXXXX")
mkdir -p "$W/rt/refrakt" "$W/cfg/refrakt" "$OUT"
chmod 700 "$W/rt"
cp "$INI" "$W/cfg/refrakt/refrakt.ini"
cp "$INI" "$OUT/refrakt.ini"
rm -f "$OUT/before.ppm" "$OUT/after.ppm" "$OUT/stats.jsonl"
xids() { journalctl -k -b 2>/dev/null | grep -c "NVRM: Xid"; }
X0=$(xids)
export PULSE_SERVER=unix:/nonexistent SDL_AUDIODRIVER=dummy PIPEWIRE_REMOTE=none
sock=rk-posthook-$$
env -u DISPLAY -u WAYLAND_DISPLAY XDG_RUNTIME_DIR="$W/rt" \
  kwin_wayland --virtual --width "${GEOM%x*}" --height "${GEOM#*x}" --socket $sock >"$W/kwin.log" 2>&1 &
kw=$!
dpid="" gp=""
cleanup() {
  [ -n "$gp" ] && kill "$gp" 2>/dev/null
  sleep 1
  [ -n "$gp" ] && kill -KILL "$gp" 2>/dev/null
  [ -n "$dpid" ] && kill "$dpid" 2>/dev/null
  kill -KILL $kw 2>/dev/null
  cp "$W/gamescope.log" "$W/refraktd.log" "$OUT/" 2>/dev/null
  cp "$W"/rt/refrakt/*.log "$OUT/" 2>/dev/null
  rm -rf "$W"
}
trap cleanup EXIT
if [ -z "${NODEPTH:-}" ]; then
  XDG_RUNTIME_DIR="$W/rt" REFRAKT_DEPTH_MODEL=${DEPTH_MODEL:-$HOME/.local/share/refrakt/models/refrakt-depth-v6.onnx} \
    nice "${REFRAKTD:-$HOME/.local/bin/refraktd}" --no-trt --socket "$W/rt/refrakt/depthd.sock" >"$W/refraktd.log" 2>&1 &
  dpid=$!
fi
for _ in $(seq 100); do [ -S "$W/rt/$sock" ] && break; sleep 0.1; done
case "$MEDIA" in
  *.png|*.jpg) app=(mpv --no-config --no-audio --vo=gpu-next --gpu-api=vulkan --fs --image-display-duration=inf
                    --vf=lavfi="[loop=loop=-1:size=1,setpts=N/60/TB]" "$MEDIA") ;;
  *) app=(mpv --no-config --no-audio --loop-file=inf --hwdec=no --vo=gpu-next --gpu-api=vulkan --fs "$MEDIA") ;;
esac
# shellcheck disable=SC2086
env -u DISPLAY XDG_RUNTIME_DIR="$W/rt" WAYLAND_DISPLAY=$sock XDG_CONFIG_HOME="$W/cfg" \
  REFRAKT_BACKGROUND=1 REFRAKT_STATS_DIR="$W/rt/refrakt" \
  REFRAKT_GS_HOOK="$BUILD/gshook/librefrakt_gamescope.so" REFRAKT_EFFECTS_DIR="$BUILD/shaders/effects" \
  REFRAKT_GS_DUMP="$OUT" REFRAKT_GS_DUMP_AT="$DUMP_AT" ${GS_ENV:-} \
  "$GS" --backend wayland -W "${GEOM%x*}" -H "${GEOM#*x}" -w "${GEOM%x*}" -h "${GEOM#*x}" -- "${app[@]}" \
  >"$W/gamescope.log" 2>&1 &
gp=$!
read -r -a cyc <<<"${CYCLE_INIS:-}"
ci=0 t=0
for _ in $(seq "$SECS"); do
  sleep 1
  t=$((t + 1))
  if [ ${#cyc[@]} -gt 0 ] && [ $((t % ${CYCLE_EVERY:-5})) -eq 0 ]; then
    cp "${cyc[$((ci % ${#cyc[@]}))]}" "$W/cfg/refrakt/refrakt.ini.new" &&
      mv "$W/cfg/refrakt/refrakt.ini.new" "$W/cfg/refrakt/refrakt.ini"
    echo "$t $(basename "${cyc[$((ci % ${#cyc[@]}))]}")" >>"$OUT/cycle.log"
    ci=$((ci + 1))
  fi
  if [ "$(xids)" != "$X0" ]; then
    echo "XID during the test: stopping" >&2
    journalctl -k -b | grep "NVRM: Xid" | tail -5 >"$OUT/XID.txt"
    exit 9
  fi
  [ -f "$W/rt/refrakt/stats.json" ] && { tr -d '\n' <"$W/rt/refrakt/stats.json"; echo; } >>"$OUT/stats.jsonl"
done
cp "$W/rt/refrakt/stats.json" "$OUT/stats.json" 2>/dev/null
exit 0
