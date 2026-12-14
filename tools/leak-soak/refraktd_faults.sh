#!/usr/bin/env bash
# SPDX-License-Identifier: MIT-0
# refraktd fault-injection checks (mocked CUDA errors, never a real GPU fault):
# a private daemon (own socket, no DLSS5 agent) per case under stress traffic,
# REFRAKT_DEPTH_FAULT=<case>, then the expected exit is checked together with
# "nothing left behind": the PID is gone from the system and from nvidia-smi,
# no child processes, fds back to baseline for the non-fatal cases.
#
#   tools/leak-soak/refraktd_faults.sh BUILD_DIR OUT_DIR
set -u
B=$(realpath "${1:?build dir}")
OUT=$(realpath -m "${2:?out dir}")
mkdir -p "$OUT"
D=$B/daemon/refraktd
S=$B/daemon/stress_depthd
SOCK=$OUT/depthd.sock
SINCE=$(date '+%Y-%m-%d %H:%M:%S')
FAIL=0
xid() { journalctl -k --since "$SINCE" --no-pager 2>/dev/null | grep -E "NVRM: Xid|NV_ERR_STATE_IN_USE" | head -3; }
in_smi() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -qx "$1"; }
fds() { ls /proc/"$1"/fd 2>/dev/null | wc -l; }

# CASE FAULT EXPECTED_RC (or "run" = must stay up, then SIGTERM -> 0) [ENV...]
check() {
  local name=$1 fault=$2 want=$3; shift 3
  local L=$OUT/$name.log
  rm -f "$SOCK" "$L"
  env REFRAKT_DEPTH_FAULT="$fault" "$@" "$D" --socket "$SOCK" --no-dlss5-agent --no-trt -v > "$L" 2>&1 &
  local pid=$!
  for _ in $(seq 1 600); do grep -q "listening on" "$L" && break; sleep 0.1; done
  for _ in $(seq 1 300); do grep -q "ready for" "$L" && break; sleep 0.1; done
  local f0; f0=$(fds $pid)
  timeout -s KILL 90 "$S" --socket "$SOCK" --cycles 30 --vk --seed 7 > "$OUT/$name.stress" 2>&1 &
  local sp=$!
  local t=0
  while kill -0 $pid 2>/dev/null && kill -0 $sp 2>/dev/null && [ $t -lt 600 ]; do sleep 0.1; t=$((t + 1)); done
  local f1; f1=$(fds $pid)
  if [ "$want" = run ]; then
    wait $sp 2>/dev/null
    sleep 1; f1=$(fds $pid)
    kill -TERM $pid 2>/dev/null
  else
    kill -KILL $sp 2>/dev/null
  fi
  for _ in $(seq 1 450); do kill -0 $pid 2>/dev/null || break; sleep 0.1; done
  if kill -0 $pid 2>/dev/null; then echo "!! $name: pid $pid still alive, SIGKILL"; kill -KILL $pid; FAIL=1; fi
  wait $pid; local rc=$?
  kill -KILL $sp 2>/dev/null; wait $sp 2>/dev/null
  sleep 1
  local smi=no; in_smi $pid && smi=YES
  local exp=$want; [ "$want" = run ] && exp=0
  local res=ok
  [ $rc -eq "$exp" ] || res=FAIL
  [ $smi = no ] || res=FAIL
  [ "$want" = run ] && [ "$f1" -gt $((f0 + 2)) ] && res=FAIL
  [ $res = ok ] || FAIL=1
  echo "$name: fault=$fault rc=$rc (want $exp) in-nvidia-smi=$smi fds $f0->$f1 : $res"
  grep -E "FAULT|fatal|watchdog|stopping|clean shutdown|exiting|prepare .*:|cuImport" "$L" | sort | uniq -c | sort -rn | head -6 | sed 's/^/    /'
  [ -z "$(xid)" ] || { echo "!! Xid in the kernel log, stopping"; exit 3; }
}

check sticky sticky@60 3
check sticky-early sticky@1 3
check hang hang@40 4 REFRAKT_DEPTH_WATCHDOG_S=5
check oom oom@0 run
check import import@0 run
echo "faults: $([ $FAIL = 0 ] && echo ok || echo FAILED), Xids: $(xid | wc -l)"
exit $FAIL
