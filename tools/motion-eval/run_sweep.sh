#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Motion-vector sweep: NVOF grid 1/2/4/8 x perf slow/medium/fast (same-frame
# two-part submit; unsupported combinations are dropped), NVOF grid 4 medium
# one-frame-late (--sameframe 0) and smoothing off/on, compute fallback (luma
# div 4 and 2, div 4 without smoothing), a ReShade FX motion shader (LumeniteFX
# PocketMV, run from the fx-repos cache, never copied) and zero motion. Quality
# on the dataset at its own resolution, timing at 1080p and 4K, then
# metrics.py prints the table.
#
# usage: tools/motion-eval/run_sweep.sh -d DATASET_DIR [-c CLIP] [-o OUT] [-b BUILD]
#        [-n MAX_FRAMES] [-t TIMING_FRAMES] [-m TIMING_MIN_REPLAYED (260)] [-q] (quick: grid 4 + 1, perf medium only)
#        [-T] (skip timing runs) [-F] (skip FX)
# env: FX_ROOT (default ~/.cache/refrakt/fx-repos), PY (ml-venv python),
#      MIN_FREE_MB (2500): every GPU run waits (max 10 min) for that much free VRAM.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BUILD=$ROOT/build-eval DS= CLIP= OUT= NMAX=0 NT=40 TMIN=260 QUICK=0 NOTIME=0 NOFX=0
while getopts "d:c:o:b:n:t:m:qTF" o; do
  case $o in
    d) DS=$OPTARG ;; c) CLIP=$OPTARG ;; o) OUT=$OPTARG ;; b) BUILD=$OPTARG ;;
    n) NMAX=$OPTARG ;; t) NT=$OPTARG ;; m) TMIN=$OPTARG ;; q) QUICK=1 ;; T) NOTIME=1 ;; F) NOFX=1 ;; *) exit 2 ;;
  esac
done
[ -n "$DS" ] || { echo "usage: $0 -d DATASET_DIR [-c CLIP] [-o OUT]" >&2; exit 2; }
DS=$(cd "$DS" && pwd)
OUT=${OUT:-${XDG_CACHE_HOME:-$HOME/.cache}/refrakt/motion-eval/$(basename "$DS")${CLIP:+-$CLIP}}
BIN=$BUILD/tools/motion-eval/refrakt-motion-eval
PY=${PY:-$HOME/.cache/refrakt/ml-venv/bin/python}
FX_ROOT=${FX_ROOT:-$HOME/.cache/refrakt/fx-repos}
LUMENITE=$FX_ROOT/lumenitefx/Shaders/lumenite_PocketMV.fx
MIN_FREE_MB=${MIN_FREE_MB:-2500}
# Every harness run in its own memory-capped scope (MEM_MAX, default 6G): it can never OOM the desktop.
WRAP=()
command -v systemd-run >/dev/null && WRAP=(systemd-run --user --scope -q -p "MemoryMax=${MEM_MAX:-6G}")
[ -x "$BIN" ] || { echo "build first: meson setup $BUILD && ninja -C $BUILD tools/motion-eval/refrakt-motion-eval" >&2; exit 1; }
mkdir -p "$OUT/timing"

# Headless: no window, no audio; keep the run off any display.
export -n DISPLAY WAYLAND_DISPLAY 2>/dev/null
export PULSE_SERVER=unix:/nonexistent SDL_AUDIODRIVER=dummy PIPEWIRE_REMOTE=none

wait_vram() {
  local t=0 free
  while :; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
    [ -z "$free" ] && return 0  # no nvidia-smi: don't block
    [ "$free" -ge "$MIN_FREE_MB" ] && return 0
    [ $t -ge 600 ] && { echo "!! only ${free} MiB VRAM free after 10 min, giving up" >&2; exit 3; }
    [ $t = 0 ] && echo ".. waiting for ${MIN_FREE_MB} MiB free VRAM (have ${free})" >&2
    sleep 10; t=$((t + 10))
  done
}

SRC=(--dataset "$DS")
[ -n "$CLIP" ] && SRC+=(--clip "$CLIP")
[ "$NMAX" != 0 ] && SRC+=(--max-frames "$NMAX")

NAMES=() DIRS=()

# run NAME EXPECT [harness args...]: quality run at the dataset resolution.
# EXPECT = "backend grid perf" that timing.json's status must show (the
# provider falls back to a supported grid/perf; such runs are dropped) or "-".
# Then timing runs at 1080p and 4K.
run() {
  local name=$1 expect=$2 got res
  shift 2
  wait_vram
  echo "== $name" >&2
  if ! "${WRAP[@]}" "$BIN" "${SRC[@]}" --out "$OUT/$name" "$@" >"$OUT/$name.log" 2>&1; then
    echo "!! $name failed (see $OUT/$name.log)" >&2; rm -rf "${OUT:?}/$name"; return 1
  fi
  tail -1 "$OUT/$name.log" >&2
  if [ "$expect" != - ]; then
    got=$("$PY" -c "import json,sys;s=json.load(open(sys.argv[1])).get('status',{});print(s.get('backend'),s.get('grid_px'),s.get('perf'))" "$OUT/$name/timing.json")
    if [ "$got" != "$expect" ]; then
      echo "   (unsupported: ran as '$got', dropped)" >&2; rm -rf "${OUT:?}/$name"; return 1
    fi
  fi
  if [ "$NOTIME" = 0 ]; then
    for res in 1920x1080 3840x2160; do
      wait_vram
      # >= 2x120 frames: the provider publishes its OF exec / stall averages every 120 samples.
      "${WRAP[@]}" "$BIN" "${SRC[@]}" --max-frames "$NT" --min-frames "$TMIN" --no-save --res $res --out "$OUT/timing/$name-$res" "$@" \
        >"$OUT/timing/$name-$res.log" 2>&1 || echo "!! timing $name $res failed" >&2
    done
  fi
  NAMES+=("$name"); DIRS+=("$OUT/$name")
}

grids="1 2 4 8" perfs="slow medium fast"
[ "$QUICK" = 1 ] && grids="4 1" perfs="medium"
for g in $grids; do
  for p in $perfs; do
    run nvof-g$g-$p "nvof $g $p" --backend nvof --sameframe 1 \
      --env REFRAKT_MOTION_NVOF_GRID=$g --env REFRAKT_MOTION_NVOF_PERF=$p
  done
done
NV=(--backend nvof --env REFRAKT_MOTION_NVOF_GRID=4 --env REFRAKT_MOTION_NVOF_PERF=medium)
run nvof-g4-medium-sf0 "nvof 4 medium" "${NV[@]}" --sameframe 0
run nvof-g4-medium-smooth0 "nvof 4 medium" "${NV[@]}" --sameframe 1 --env REFRAKT_MOTION_SMOOTH=0
run nvof-g4-medium-smooth1 "nvof 4 medium" "${NV[@]}" --sameframe 1 --env REFRAKT_MOTION_SMOOTH=1
run compute-div4 - --backend compute --env REFRAKT_MOTION_LUMA_DIV=4
run compute-div2 - --backend compute --env REFRAKT_MOTION_LUMA_DIV=2
run compute-div4-smooth0 - --backend compute --env REFRAKT_MOTION_LUMA_DIV=4 --env REFRAKT_MOTION_SMOOTH=0
if [ "$NOFX" = 0 ] && [ -f "$LUMENITE" ]; then
  # tFlow: RG16F at BUFFER/8, UV offset current -> previous (prevUV = uv + flow).
  run lumenite-pocketmv - --fx-root "$FX_ROOT" --fx "$LUMENITE:Lumenite_PocketMV:tFlow:tConfidence" --fx-units uv
fi
NAMES+=(zero) DIRS+=(@zero)

IFS=,; names="${NAMES[*]}"; unset IFS
"$PY" "$ROOT/tools/motion-eval/metrics.py" --dataset "$DS" ${CLIP:+--clip "$CLIP"} \
  --names "$names" --json "$OUT/results.json" "${DIRS[@]}" | tee "$OUT/results.md"

if [ "$NOTIME" = 0 ]; then
  {
  echo
  echo "| config | 1080p median ms | 1080p p95 | 4K median ms | 4K p95 | 1080p OF exec ms | backend/grid/perf | same-frame | smooth |"
  echo "|---|---|---|---|---|---|---|---|---|"
  for n in "${NAMES[@]}"; do
    [ "$n" = zero ] && continue
    "$PY" - "$OUT/timing/$n-1920x1080/timing.json" "$OUT/timing/$n-3840x2160/timing.json" "$n" <<'EOF'
import json, os, sys
def g(p):
    return json.load(open(p)) if os.path.exists(p) else None
a, b, n = g(sys.argv[1]), g(sys.argv[2]), sys.argv[3]
f = lambda t, k: "-" if not t else f"{t['gpu_record'][k]:.3f}"
s = (a or b or {}).get("status", {})
of = (a or {}).get("of_exec", {})
ofs = f"{of['median_ms']:.3f}" if of.get("n") else "-"
cfg = f"{s.get('backend','fx')}/{s.get('grid_px','-')}/{s.get('perf','-') or '-'}"
sf = "-" if not s else ("yes" if s.get("same_frame") else "no")
sm = "-" if not s else ("on" if s.get("smooth") else "off")
print(f"| {n} | {f(a,'median_ms')} | {f(a,'p95_ms')} | {f(b,'median_ms')} | {f(b,'p95_ms')} | {ofs} | {cfg} | {sf} | {sm} |")
EOF
  done
  } | tee "$OUT/timing.md"
fi
echo "results: $OUT/results.md $OUT/results.json" >&2
