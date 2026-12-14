#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Watchdog for a Frame Warp test session (run in the background next to the game).
# Every 2 s: kills OUR game (cp2077_session.sh kill: only processes tagged REFRAKT_CONFIG=$R/refrakt.ini)
# when MemAvailable < ${FW_MIN_AVAIL_MB:-3072} MB, GPU memory used > ${FW_MAX_VRAM_MB:-15872} MB, or any NVIDIA Xid
# appears in the kernel log; also stops after ${FW_MAX_S:-660} s. Logs peak game RSS and VRAM to $R/logs/fw_guard.log.
R=${R:-$HOME/.cache/refrakt/framewarp/run}
HERE=$(cd "$(dirname "$0")" && pwd)
LOG=$R/logs/fw_guard.log
since=$(date '+%F %T'); start=$(date +%s)
peak_rss=0; peak_vram=0
log() { echo "$(date +%T) $*" >> "$LOG"; }
stop() { log "STOP: $*"; touch "$R/STOP"; R=$R "$HERE/cp2077_session.sh" kill; log "peak game RSS ${peak_rss} MB, peak VRAM ${peak_vram} MB"; exit 0; }
log "guard start (min avail ${FW_MIN_AVAIL_MB:-3072} MB, max VRAM ${FW_MAX_VRAM_MB:-15872} MB)"
while :; do
  avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  rss=0
  for p in /proc/[0-9]*; do
    if { tr '\0' '\n' < "$p/environ"; } 2>/dev/null | grep -qx "REFRAKT_CONFIG=$R/refrakt.ini"; then
      r=$(awk '/VmRSS/ {print int($2/1024)}' "$p/status" 2>/dev/null); rss=$((rss + ${r:-0}))
    fi
  done
  [ "$rss" -gt "$peak_rss" ] && peak_rss=$rss
  [ "${vram:-0}" -gt "$peak_vram" ] && peak_vram=$vram
  [ "$avail" -lt "${FW_MIN_AVAIL_MB:-3072}" ] && stop "MemAvailable ${avail} MB"
  [ "${vram:-0}" -gt "${FW_MAX_VRAM_MB:-15872}" ] && stop "VRAM ${vram} MB"
  journalctl -k --since "$since" --no-pager -q 2>/dev/null | grep -q "Xid" && stop "Xid in kernel log"
  [ $(( $(date +%s) - start )) -gt "${FW_MAX_S:-660}" ] && stop "time limit"
  [ -e "$R/guard.quit" ] && { log "quit requested; peak game RSS ${peak_rss} MB, peak VRAM ${peak_vram} MB"; exit 0; }
  [ $(( $(date +%s) % 30 )) -lt 2 ] && log "avail ${avail} MB, VRAM ${vram} MB, game RSS ${rss} MB"
  sleep 2
done
