#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Cyberpunk 2077 depth capture session (refrakt injector, GE-Proton, no Steam client window).
#
#   session.sh kwin                 start the hidden kwin (dbus-run-session, socket rfx-cp2077);
#                                   writes $R/display (Xwayland DISPLAY) and $R/kwin.pid
#   session.sh game REC_DIR [EVERY] launch the game muted with refrakt inject --record into the kwin
#   session.sh kill                 stop the game (wineserver -k + our processes) and the kwin
#   session.sh restore BACKUP       restore saves + settings from a save-backups snapshot
#
# Env: R (run dir, default ~/.cache/refrakt/cp2077-run), BACKUP (save backup, for game: settings source),
#      STEAM_ACCOUNT (Steam userdata account dir; default: the most recently used one)
R=${R:-$HOME/.cache/refrakt/cp2077-run}
S=$HOME/.local/share/Steam
G="$S/steamapps/common/Cyberpunk 2077"
PFX=$S/steamapps/compatdata/1091500/pfx
# Steam account (userdata/<id>): $STEAM_ACCOUNT, else the newest userdata dir
STEAM_ACCOUNT=${STEAM_ACCOUNT:-$(ls -1t "$S/userdata" 2>/dev/null | grep -E '^[0-9]+$' | grep -vx 0 | head -n1)}
UD="$S/userdata/${STEAM_ACCOUNT:?no Steam userdata dir found; set STEAM_ACCOUNT}/1091500"
U="$PFX/drive_c/users/steamuser"
PROTON="$S/compatibilitytools.d/GE-Proton11-11-x86_64/proton"
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$R/logs" "$R/rt" && chmod 700 "$R/rt"

case $1 in
kwin)
  cat > "$R/inner.sh" <<EOF
#!/bin/sh
echo "\$DISPLAY" > "$R/display"
exec sleep infinity
EOF
  chmod +x "$R/inner.sh"; rm -f "$R/display"
  # own config dir (never the user's kwinrc): let Xwayland's XTest (xdotool) through EIS without
  # the permission prompt, which nobody can answer in a hidden session
  mkdir -p "$R/xdgconfig"; printf '[Xwayland]\nXwaylandEisNoPrompt=true\n' > "$R/xdgconfig/kwinrc"
  env -u DISPLAY -u WAYLAND_DISPLAY XDG_CONFIG_HOME="$R/xdgconfig" setsid dbus-run-session -- kwin_wayland --virtual --xwayland \
    --no-lockscreen --no-global-shortcuts --socket rfx-cp2077 --width 1920 --height 1080 \
    --exit-with-session "$R/inner.sh" > "$R/logs/kwin.log" 2>&1 &
  echo $! > "$R/kwin.pid"
  for _ in $(seq 40); do [ -s "$R/display" ] && break; sleep 0.5; done
  echo "kwin pid $(cat "$R/kwin.pid") display $(cat "$R/display")"
  ;;
game)
  rec=${2:?rec dir}; every=${3:-1}
  B=${BACKUP:?BACKUP=save backup dir}
  python3 "$HERE/settings.py" "$B/appdata_local/Cyberpunk 2077/UserSettings.json" \
    "$U/AppData/Local/CD Projekt Red/Cyberpunk 2077/UserSettings.json"
  unset DISPLAY WAYLAND_DISPLAY
  export DISPLAY=$(cat "$R/display")
  # mute: no PulseAudio / PipeWire server reachable
  export PULSE_SERVER=unix:/nonexistent SDL_AUDIODRIVER=dummy PIPEWIRE_REMOTE=none
  # turn 1's game.out showed ALSA underruns (winealsa had found a device): only winealsa, onto ALSA's null device
  export WINEDLLOVERRIDES="winepulse.drv=d;wineoss.drv=d"  # winealsa stays: the game crashes with no audio device
  export ALSA_CONFIG_PATH=$R/alsa-null.conf
  printf 'pcm.!default { type null }\n' > "$R/alsa-null.conf"
  export XDG_RUNTIME_DIR=$R/rt REFRAKT_CONFIG=$R/refrakt.ini PATH=$R/shim:$PATH
  export STEAM_COMPAT_DATA_PATH=$S/steamapps/compatdata/1091500 STEAM_COMPAT_CLIENT_INSTALL_PATH=$S
  export STEAM_COMPAT_INSTALL_PATH="$G" SteamAppId=1091500 SteamGameId=1091500
  export REFRAKT_LOG_FILE=$R/logs/layer.log REFRAKT_INJ_DEBUG=${REFRAKT_INJ_DEBUG:-0}
  export WINEDEBUG=-all DXVK_LOG_LEVEL=none VKD3D_DEBUG=none
  # REUSE-IgnoreStart
  [ -f "$R/refrakt.ini" ] || printf '; SPDX-License-Identifier: MIT-0\n[general]\nenabled = true\nchain =\n' > "$R/refrakt.ini"
  # REUSE-IgnoreEnd
  cd "$G/bin/x64"
  exec refrakt inject --record "$rec" --record-every "$every" -- \
    "$PROTON" waitforexitandrun "$G/bin/x64/Cyberpunk2077.exe" --launcher-skip -skipStartScreen -nosound
  ;;
kill)
  WINEPREFIX=$PFX timeout 10 "$S/compatibilitytools.d/GE-Proton11-11-x86_64/files/bin/wineserver" -k 2>/dev/null
  sleep 1
  for p in /proc/[0-9]*; do
    if { tr '\0' '\n' < "$p/environ"; } 2>/dev/null | grep -qx "REFRAKT_CONFIG=$R/refrakt.ini"; then
      kill -9 "${p#/proc/}" 2>/dev/null
    fi
  done
  [ "$2" = all ] && [ -f "$R/kwin.pid" ] && kill -- -"$(cat "$R/kwin.pid")" 2>/dev/null
  true
  ;;
backup)  # snapshot saves + settings + configs -> ~/.cache/refrakt/save-backups/cp2077-<time>; prints the dir
  B=$HOME/.cache/refrakt/save-backups/cp2077-$(date +%Y%m%d-%H%M%S)
  mkdir -p "$B"
  rsync -aHX "$U/Saved Games/CD Projekt Red/" "$B/saves/"
  rsync -aHX "$U/AppData/Local/CD Projekt Red/" "$B/appdata_local/"
  rsync -aHX "$G/r6/config/" "$B/r6_config/"
  rsync -aHX "$G/engine/config/" "$B/engine_config/"
  rsync -aHX "$G/r6/cache/" "$B/r6_cache/"
  rsync -aHX "$UD/" "$B/userdata/"
  for f in user.reg system.reg userdef.reg; do cp -a "$PFX/$f" "$B/$f"; done
  echo "$B"
  ;;
verify)  # list what differs from a backup (empty = identical)
  B=${2:?backup}
  rsync -aHXnc --delete --itemize-changes "$B/saves/" "$U/Saved Games/CD Projekt Red/"
  rsync -aHXnc --delete --itemize-changes "$B/appdata_local/" "$U/AppData/Local/CD Projekt Red/"
  rsync -aHXnc --delete --itemize-changes "$B/r6_config/" "$G/r6/config/"
  rsync -aHXnc --delete --itemize-changes "$B/engine_config/" "$G/engine/config/"
  rsync -aHXnc --delete --itemize-changes "$B/userdata/" "$UD/"
  ;;
saves)  # put the backed-up save folder back (the game autosaves over the user's rotation)
  rsync -aHX --delete "${2:?backup}/saves/" "$U/Saved Games/CD Projekt Red/"
  ;;
restore)
  B=${2:?backup}
  rsync -aHX --delete "$B/saves/" "$U/Saved Games/CD Projekt Red/"
  rsync -aHX --delete "$B/appdata_local/" "$U/AppData/Local/CD Projekt Red/"
  rsync -aHX --delete "$B/r6_config/" "$G/r6/config/"
  rsync -aHX --delete "$B/engine_config/" "$G/engine/config/"
  rsync -aHX --delete "$B/r6_cache/" "$G/r6/cache/"
  rsync -aHX --delete "$B/userdata/" "$UD/"
  for f in user.reg system.reg userdef.reg; do cp -a "$B/$f" "$PFX/$f"; done
  rsync -aHXnc --delete --itemize-changes "$B/saves/" "$U/Saved Games/CD Projekt Red/" | head
  rsync -aHXnc --delete --itemize-changes "$B/appdata_local/" "$U/AppData/Local/CD Projekt Red/" | head
  echo restored
  ;;
esac
