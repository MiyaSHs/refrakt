#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Palworld engine motion-vector + G-buffer clip capture (scratch prefix, hidden kwin, muted).
#   pal_mv_session.sh up            hidden kwin (socket rfx-motion) -> $M/display
#   pal_mv_session.sh game          Palworld under refrakt inject, every-frame recording gated by $M/trigger,
#                                   MV + G-buffer candidates, in transient unit refrakt-motion-pal (MemoryMax=10G)
#   pal_mv_session.sh down          stop the game + kwin, restore the user's Palworld mods from BACKUP
# Env: M (work dir, default ~/.cache/refrakt/motion-cap: lib/ layer, xdgdata/ manifest, bin/refrakt shim,
#      refrakt.ini empty chain), BACKUP (save-backups/palworld-* with Mods-gamedir/, for `down`).
set -u
M=${M:-$HOME/.cache/refrakt/motion-cap}
D=$(cd "$(dirname "$0")/../palworld" && pwd)
case $1 in
up)
  KWIN_LOG=$M/logs KWIN_CFG=$M/xdgconfig bash "$D/kwin_up.sh" rfx-motion | tee "$M/kwin.txt"
  [ -n "$(awk '{print $2}' "$M/kwin.txt")" ] || { echo "no hidden display" >&2; exit 3; }
  awk '{print $2}' "$M/kwin.txt" > "$M/display"
  ;;
game)
  echo 0 > "$M/trigger"
  systemd-run --user --collect -q --unit refrakt-motion-pal -p MemoryMax=10G \
    -p StandardOutput=file:"$M/logs/game.out" -p StandardError=inherit \
    env KDISP="$(cat "$M/display")" PAL_REC="$M/rec" PAL_LOG="$M/logs" REC_EVERY=0 \
      PATH="$M/bin:$PATH" XDG_DATA_HOME="$M/xdgdata" REFRAKT_CONFIG="$M/refrakt.ini" \
      REFRAKT_RECORD_MV=1 REFRAKT_RECORD_GBUFFER=1 REFRAKT_RECORD_TRIGGER="$M/trigger" \
      REFRAKT_RECORD_BURST=${BURST:-3} REFRAKT_INJ_DEBUG=${INJ_DEBUG:-0} REFRAKT_RECORD_MV_TOP=${MV_TOP:-3} \
      bash "$D/pal_launch.sh" inject
  ;;
down)
  echo 0 > "$M/trigger"
  systemctl --user stop refrakt-motion-pal 2>/dev/null
  bash "$D/pal_kill.sh"
  pid=$(awk '{print $1}' "$M/kwin.txt" 2>/dev/null)
  [ -n "$pid" ] && kill -- -"$pid" 2>/dev/null  # kwin_up.sh: pid = process-group leader
  [ -n "${BACKUP:-}" ] && bash "$D/pal_restore_mods.sh" "$BACKUP"
  ;;
esac
