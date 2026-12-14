#!/usr/bin/env bash
# SPDX-License-Identifier: MIT-0
# refraktd stress run: connect/disconnect cycles, size changes, invalid HELLOs,
# clients killed mid-frame (memfd and Vulkan opaque-fd transports), SIGTERM
# under load, model switches (daemon restarts) and SIGTERM during a TensorRT
# build. One daemon at a time, every step under a hard timeout, and the kernel
# log is watched for NVIDIA Xid lines: the first one stops everything.
#
#   daemon/tests/stress_depthd.sh BUILD_DIR [OUT_DIR]
#
# Env: REFRAKT_ORT_LIB (ONNX Runtime with the CUDA EP), REFRAKT_TRT_LIBS,
#      STRESS_MODELS (default: depth-anything-v2-small refrakt-depth-tf2-v0),
#      STRESS_SKIP_TRT=1 (skip the TensorRT phase), STRESS_TOTAL_S (default 1500).
# Exit: 0 ok, 1 a step failed, 3 an Xid appeared (stopped at once).
set -u
B=$(realpath "${1:?build dir}")
OUT=${2:-${XDG_RUNTIME_DIR:-/tmp}/refrakt-stress}
mkdir -p "$OUT"
D=$B/daemon/refraktd
S=$B/daemon/stress_depthd
[ -x "$D" ] && [ -x "$S" ] || { echo "build refraktd and stress_depthd first"; exit 1; }
SOCK=$OUT/depthd.sock
MODELS=${STRESS_MODELS:-depth-anything-v2-small refrakt-depth-tf2-v0}
TOTAL=${STRESS_TOTAL_S:-1500}
ORT=()
[ -n "${REFRAKT_ORT_LIB:-}" ] && ORT=(--ort-lib "$REFRAKT_ORT_LIB")
T0=$(date +%s)
SINCE=$(date '+%Y-%m-%d %H:%M:%S')
DPID=
FAIL=0

xid() {  # any NVIDIA Xid since the run started?
  journalctl -k --since "$SINCE" --no-pager 2>/dev/null | grep -E "NVRM: Xid|NV_ERR_STATE_IN_USE" | head -3
}
stop_daemon() {  # SIGTERM, then wait for the clean shutdown (watchdog limit 30 s + margin)
  [ -n "$DPID" ] || return 0
  kill -TERM "$DPID" 2>/dev/null
  for _ in $(seq 1 400); do kill -0 "$DPID" 2>/dev/null || break; sleep 0.1; done
  if kill -0 "$DPID" 2>/dev/null; then
    echo "!! refraktd did not exit 40 s after SIGTERM; SIGKILL"
    kill -KILL "$DPID"; FAIL=1
  fi
  wait "$DPID" 2>/dev/null; local rc=$?
  DPID=
  return $rc
}
abort_on_xid() {
  local x; x=$(xid)
  if [ -n "$x" ]; then
    echo "!! Xid in the kernel log, stopping:"; echo "$x"
    pkill -KILL -f "$S --socket $SOCK" 2>/dev/null
    stop_daemon
    exit 3
  fi
  if [ $(( $(date +%s) - T0 )) -gt "$TOTAL" ]; then
    echo "!! total time limit ${TOTAL}s reached"; pkill -KILL -f "$S --socket $SOCK"; stop_daemon; exit 1
  fi
}
start_daemon() {  # MODEL LOG [extra args...]
  local model=$1 log=$2; shift 2
  rm -f "$SOCK"
  "$D" --model "$model" --socket "$SOCK" "${ORT[@]}" -v "$@" > "$log" 2>&1 &
  DPID=$!
  for _ in $(seq 1 600); do
    grep -q "listening on" "$log" && return 0
    kill -0 "$DPID" 2>/dev/null || { echo "!! refraktd died at start:"; tail -5 "$log"; DPID=; return 1; }
    abort_on_xid
    sleep 0.1
  done
  echo "!! refraktd not listening after 60 s"; stop_daemon; return 1
}
run() {  # LABEL TIMEOUT stress args...  (Xid watch every 2 s while it runs)
  local label=$1 to=$2; shift 2
  echo "== $label"
  timeout -s KILL "$to" "$S" --socket "$SOCK" "$@" > "$OUT/$label.out" 2>&1 &
  local p=$!
  while kill -0 $p 2>/dev/null; do abort_on_xid; sleep 2; done
  wait $p; local rc=$?
  grep -E "^stress" "$OUT/$label.out" | tail -5
  [ $rc -eq 0 ] || { echo "!! $label failed (rc $rc)"; tail -3 "$OUT/$label.out"; FAIL=1; }
  kill -0 "$DPID" 2>/dev/null || { echo "!! refraktd is gone"; FAIL=1; }
}
check_shutdown() {  # LOG RC
  if [ "$2" -eq 0 ] && grep -qE "clean shutdown|exiting \(an engine build" "$1"; then
    echo "   shutdown ok: $(grep -E 'clean shutdown|exiting \(' "$1" | tail -1)"
  else
    echo "!! shutdown rc $2: $(tail -2 "$1" | tr '\n' ' ')"; FAIL=1
  fi
}

seed=1
for m in $MODELS; do
  L=$OUT/refraktd-$m.log
  echo "### model $m (CUDA EP, TensorRT off)"
  start_daemon "$m" "$L" --no-trt || { FAIL=1; continue; }
  run "$m-shm" 300 --cycles 40 --seed $((seed++)) --fixed
  run "$m-vk" 300 --cycles 40 --seed $((seed++)) --vk
  run "$m-vk-procs-kills" 200 --cycles 25 --procs 3 --seed $((seed++)) --vk --deadline 90
  run "$m-shm-procs-kills" 200 --cycles 25 --procs 3 --seed $((seed++)) --fixed --deadline 60
  # SIGTERM while clients are mid-frame: the daemon must drain and exit 0.
  timeout -s KILL 120 "$S" --socket "$SOCK" --cycles 100000 --procs 2 --vk --seed $((seed++)) --deadline 60 \
    > "$OUT/$m-sigterm.out" 2>&1 &
  SP=$!
  sleep 6; abort_on_xid
  stop_daemon; rc=$?
  check_shutdown "$L" $rc
  kill -KILL $SP 2>/dev/null; pkill -KILL -f "$S --socket $SOCK" 2>/dev/null; wait $SP 2>/dev/null
  grep -E "fatal|watchdog|rejected" "$L" | sort | uniq -c | head -5
  abort_on_xid
done

if [ -z "${STRESS_SKIP_TRT:-}" ]; then
  m=${MODELS%% *}
  echo "### TensorRT: cached engine, traffic, SIGTERM"
  L=$OUT/refraktd-trt.log
  if start_daemon "$m" "$L" --trt; then
    run "trt-vk" 300 --cycles 40 --seed $((seed++)) --vk
    stop_daemon; check_shutdown "$L" $?
    grep -E "session ready|TensorRT skipped|failed" "$L" | head -3
  else FAIL=1; fi
  abort_on_xid
  echo "### TensorRT: SIGTERM during a fresh engine build (scratch HOME)"
  L=$OUT/refraktd-trt-fresh.log
  H=$OUT/home; rm -rf "$H"; mkdir -p "$H"
  # The scratch HOME only moves the engine cache: resolve the model, ORT and
  # TensorRT libraries against the real HOME first.
  MP=$m; [[ $MP == */* ]] || MP=$HOME/.local/share/refrakt/models/$m.onnx
  ORTL=${REFRAKT_ORT_LIB:-$(ls "$HOME"/.local/share/refrakt/venv/lib/python3*/site-packages/onnxruntime/capi/libonnxruntime.so* \
    "$HOME"/.local/share/dlssnr/depthenv/lib/python3*/site-packages/onnxruntime/capi/libonnxruntime.so* 2>/dev/null | head -1)}
  TRTL=${REFRAKT_TRT_LIBS:-$(ls -d "$HOME"/.cache/refrakt/trt-venv/lib/python3*/site-packages/tensorrt_libs 2>/dev/null | head -1)}
  if HOME=$H REFRAKT_ORT_LIB=$ORTL REFRAKT_TRT_LIBS=$TRTL start_daemon "$MP" "$L" --trt; then
    grep -q "TensorRT session failed\|TensorRT skipped" "$L" && echo "   (TensorRT not building: $(grep -m1 TensorRT "$L"))"
    run "trt-fresh-vk" 120 --cycles 10 --seed $((seed++)) --vk
    stop_daemon; check_shutdown "$L" $?
  else FAIL=1; fi
  rm -rf "$H"
  abort_on_xid
fi
echo "### done in $(( $(date +%s) - T0 )) s, Xids: $(xid | wc -l), $([ $FAIL = 0 ] && echo ok || echo FAILED)"
exit $FAIL
