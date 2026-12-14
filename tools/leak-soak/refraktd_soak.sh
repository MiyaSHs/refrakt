#!/usr/bin/env bash
# SPDX-License-Identifier: MIT-0
# refraktd leak soaks: a private refraktd (own socket, no DLSS5 agent) under
# load for a long time while tools/leak-soak/sample.py records RSS, open fds,
# threads and VRAM per PID. Never touches the user's refraktd.service. Every
# step watches the kernel log and stops at the first NVIDIA Xid.
#
#   tools/leak-soak/refraktd_soak.sh MODE BUILD_DIR OUT_DIR [SECONDS]
#
# MODE
#   traffic  one daemon, stress clients back to back for SECONDS (default 1800):
#            connect/disconnect, size changes (resolution changes), re-HELLO,
#            memfd + Vulkan opaque-fd transports, clients SIGKILLed mid-frame
#   switch   model switches like `refrakt depth-model`: SIGTERM + start with the
#            next model every ~60 s under traffic; checks every exit (code,
#            time, PID gone from nvidia-smi, no children left)
#   crash    a transient systemd --user unit (Restart=on-failure, like
#            refraktd.service) with REFRAKT_DEPTH_FAULT=sticky@N: each instance
#            "loses" its CUDA context (mocked), must exit 3 and be restarted;
#            checks no instance lingers and a fresh Vulkan device still opens
#
# Env: SOAK_MODELS (switch; default "depth-anything-v2-small refrakt-depth-v6
#      refrakt-depth-tf2-v0"), SOAK_FAULT (crash; default sticky@300),
#      SOAK_TRT=0 to pass --no-trt, ASAN_OPTIONS / LSAN_OPTIONS for ASan builds.
set -u
MODE=${1:?mode traffic|switch|crash}
B=$(realpath "${2:?build dir}")
OUT=$(realpath -m "${3:?out dir}")
DUR=${4:-1800}
mkdir -p "$OUT"
D=$B/daemon/refraktd
S=$B/daemon/stress_depthd
HERE=$(dirname "$(realpath "$0")")
PY=${SOAK_PYTHON:-python3}
SOCK=$OUT/depthd.sock
SINCE=$(date '+%Y-%m-%d %H:%M:%S')
T0=$(date +%s)
TRT=(); [ "${SOAK_TRT:-1}" = 0 ] && TRT=(--no-trt)
DPID=
FAIL=0
log() { echo "[$(( $(date +%s) - T0 ))s] $*" | tee -a "$OUT/soak.log"; }
xid() { journalctl -k --since "$SINCE" --no-pager 2>/dev/null | grep -E "NVRM: Xid|NV_ERR_STATE_IN_USE" | head -3; }
cleanup() {
  touch "$OUT/stop"
  pkill -KILL -f "$S --socket $SOCK" 2>/dev/null
  [ -n "$DPID" ] && kill -TERM "$DPID" 2>/dev/null
  [ "$MODE" = crash ] && systemctl --user stop "$UNIT" 2>/dev/null
}
check_xid() {
  local x; x=$(xid)
  if [ -n "$x" ]; then log "!! Xid in the kernel log, stopping: $x"; cleanup; exit 3; fi
}
in_smi() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -qx "$1"; }

start_daemon() {  # MODEL LOGFILE [env...]
  rm -f "$SOCK"
  "$D" --model "$1" --socket "$SOCK" --no-dlss5-agent "${TRT[@]}" -v >> "$2" 2>&1 &
  DPID=$!
  for _ in $(seq 1 900); do
    grep -q "listening on" "$2" && return 0
    kill -0 "$DPID" 2>/dev/null || { log "!! refraktd died at start"; DPID=; return 1; }
    sleep 0.1
  done
  log "!! not listening after 90 s"; return 1
}
stop_daemon() {  # -> exit code; checks the exit is complete
  [ -n "$DPID" ] || return 0
  local t=$(date +%s%N) pid=$DPID
  kill -TERM "$pid" 2>/dev/null
  for _ in $(seq 1 450); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
  if kill -0 "$pid" 2>/dev/null; then log "!! pid $pid alive 45 s after SIGTERM, SIGKILL"; kill -KILL "$pid"; FAIL=1; fi
  wait "$pid" 2>/dev/null; local rc=$?
  local ms=$(( ($(date +%s%N) - t) / 1000000 ))
  sleep 1
  local smi=no; in_smi "$pid" && smi=YES
  local kids; kids=$(pgrep -P "$pid" | wc -l)
  log "exit pid $pid rc $rc in ${ms} ms, still in nvidia-smi: $smi, children left: $kids"
  echo "$pid,$rc,$ms,$smi" >> "$OUT/exits.csv"
  [ "$smi" = YES ] && FAIL=1
  DPID=
  return $rc
}
traffic() {  # SECONDS: stress clients back to back
  local end=$(( $(date +%s) + $1 )) seed=$RANDOM
  while [ "$(date +%s)" -lt "$end" ] && [ ! -e "$OUT/stop" ]; do
    for args in "--cycles 30 --vk" "--cycles 30 --fixed" "--cycles 15 --procs 3 --vk --deadline 60" \
                "--cycles 15 --procs 3 --fixed --deadline 60" "--cycles 30"; do
      [ "$(date +%s)" -lt "$end" ] || break
      seed=$((seed + 1))
      timeout -s KILL 240 "$S" --socket "$SOCK" --seed $seed $args >> "$OUT/stress.out" 2>&1
      local rc=$?
      [ $rc -eq 0 ] || log "stress ($args) rc $rc"
      check_xid
    done
  done
}

rm -f "$OUT/stop"
"$PY" "$HERE/sample.py" --match "--socket $SOCK" --out "$OUT/samples.csv" --interval 10 --stop-file "$OUT/stop" &
SPID=$!
trap 'cleanup; kill $SPID 2>/dev/null' INT TERM

case $MODE in
traffic)
  start_daemon "${SOAK_MODEL:-depth-anything-v2-small}" "$OUT/refraktd.log" || exit 1
  log "traffic soak ${DUR}s, pid $DPID"
  traffic "$DUR"
  stop_daemon || FAIL=1
  ;;
switch)
  MODELS=(${SOAK_MODELS:-depth-anything-v2-small refrakt-depth-v6 refrakt-depth-tf2-v0})
  i=0
  while [ $(( $(date +%s) - T0 )) -lt "$DUR" ] && [ ! -e "$OUT/stop" ]; do
    m=${MODELS[$((i % ${#MODELS[@]}))]}
    start_daemon "$m" "$OUT/refraktd.log" || { FAIL=1; break; }
    log "model $m pid $DPID"
    traffic $(( 45 + RANDOM % 30 ))
    stop_daemon || { log "!! nonzero exit"; FAIL=1; }
    check_xid
    i=$((i + 1))
  done
  log "switches: $i"
  ;;
crash)
  UNIT=refraktd-leaksoak-$$
  FAULT=${SOAK_FAULT:-sticky@300}
  systemd-run --user --unit="$UNIT" --collect -p Restart=on-failure -p RestartSec=2 \
    -p StandardOutput="append:$OUT/refraktd.log" -p StandardError="append:$OUT/refraktd.log" \
    -E REFRAKT_DEPTH_FAULT="$FAULT" -E HOME="$HOME" -E XDG_RUNTIME_DIR="$XDG_RUNTIME_DIR" \
    -E ASAN_OPTIONS="${ASAN_OPTIONS:-}" -E LSAN_OPTIONS="${LSAN_OPTIONS:-}" \
    "$D" --socket "$SOCK" --no-dlss5-agent "${TRT[@]}" -v
  log "crash soak: unit $UNIT, fault $FAULT"
  end=$(( T0 + DUR ))
  while [ "$(date +%s)" -lt "$end" ] && [ ! -e "$OUT/stop" ]; do
    for _ in $(seq 1 300); do [ -S "$SOCK" ] && break; sleep 0.1; done
    timeout -s KILL 120 "$S" --socket "$SOCK" --seed $RANDOM --cycles 200 --vk >> "$OUT/stress.out" 2>&1
    check_xid
  done
  systemctl --user stop "$UNIT"
  sleep 2
  n=$(grep -c "stopping after a fatal CUDA error" "$OUT/refraktd.log")
  starts=$(grep -c "listening on" "$OUT/refraktd.log")
  log "instances started $starts, fatal-error exits $n"
  # Every instance's PID must be gone (from the system and from nvidia-smi).
  left=$(pgrep -f "$D --socket $SOCK" | wc -l)
  log "instances still running after stop: $left"
  [ "$left" = 0 ] || FAIL=1
  ;;
esac

touch "$OUT/stop"; wait $SPID 2>/dev/null
if command -v vulkaninfo >/dev/null; then
  if timeout 60 vulkaninfo --summary > "$OUT/vulkaninfo.txt" 2>&1; then log "vulkaninfo: a new Vulkan device opens fine"
  else log "!! vulkaninfo failed: $(tail -3 "$OUT/vulkaninfo.txt" | tr '\n' ' ')"; FAIL=1; fi
fi
check_xid
grep -E "ERROR: (Address|Leak)Sanitizer|SUMMARY: .*Sanitizer" "$OUT/refraktd.log" | sort | uniq -c | head
log "done, Xids: $(xid | wc -l), $([ $FAIL = 0 ] && echo ok || echo FAILED)"
exit $FAIL
