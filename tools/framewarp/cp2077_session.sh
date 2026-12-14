#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Frame Warp feasibility session for Cyberpunk 2077 under GE-Proton (hidden kwin, muted, refrakt layer OFF).
#
#   cp2077_session.sh kwin                  hidden kwin --virtual + Xwayland (via tools/capture/cp2077/session.sh)
#   cp2077_session.sh install               snapshot bin/x64 (restore list), copy dxgi.dll(ReShade 6.8.0 add-on) + FrameWarp.addon64 ($FW_ADDON, default the fork's build)
#                               [+ nvngx_latewarp.dll if $FW_LATEWARP is set] + ReShade.ini
#   cp2077_session.sh settings BACKUP       session UserSettings.json: 1080p, Low preset + textures, DLSS + DLSS FG on, RT/RR off
#   cp2077_session.sh game                  launch muted, no refrakt / DLSSNR layer, ReShade via dxgi=n,b
#   cp2077_session.sh kill [all]            stop our game (+ kwin)
#   cp2077_session.sh uninstall             remove every file in bin/x64 that was not there at install; check the rest is unchanged
R=${R:-$HOME/.cache/refrakt/framewarp/run}
S=$HOME/.local/share/Steam
G="$S/steamapps/common/Cyberpunk 2077"
BIN="$G/bin/x64"
PFX=$S/steamapps/compatdata/1091500/pfx
U="$PFX/drive_c/users/steamuser"
PROTON="$S/compatibilitytools.d/GE-Proton11-11-x86_64/proton"
DL=$HOME/.cache/refrakt/framewarp/dl
# capture helpers: $CAP (fw_run.sh exports it, since it runs a copy of this script), else next to this script
CAP=${CAP:-$(cd "$(dirname "$0")/../capture/cp2077" && pwd)}
mkdir -p "$R/logs" "$R/rt" && chmod 700 "$R/rt"
export R
. "$CAP/../../lib/hidden-display.sh"

case $1 in
kwin) exec "$CAP/session.sh" kwin ;;
install)
  [ -e "$R/pre-bin.sha" ] && { echo "already installed (pre-bin.sha exists)"; exit 1; }
  (cd "$BIN" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$R/pre-bin.sha"
  for f in dxgi.dll FrameWarp.addon64 ReShade.ini nvngx_latewarp.dll framewarp-selftest.on; do
    [ -e "$BIN/$f" ] && { echo "refusing: $BIN/$f already exists"; rm -f "$R/pre-bin.sha"; exit 1; }
  done
  cp "$DL/reshade/x/ReShade64.dll" "$BIN/dxgi.dll"
  # FW_NO_ADDON=1: ReShade alone (control run); FW_TOUCH="a.on b.off": switch files beside the add-on
  [ -n "${FW_NO_ADDON:-}" ] || cp "${FW_ADDON:-$HOME/.local/share/refrakt/framewarp/files/FrameWarp.addon64}" "$BIN/FrameWarp.addon64"
  for f in ${FW_TOUCH:-}; do [ -e "$BIN/$f" ] || touch "$BIN/$f"; done
  [ -n "${FW_SELFTEST:-}" ] && touch "$BIN/framewarp-selftest.on"
  [ -n "$FW_LATEWARP" ] && cp "$FW_LATEWARP" "$BIN/nvngx_latewarp.dll"
  cat > "$BIN/ReShade.ini" <<'EOF'
[GENERAL]
EffectSearchPaths=
TextureSearchPaths=
PerformanceMode=1
[OVERLAY]
TutorialProgress=4
ShowFPS=0
ShowClock=0
[INPUT]
KeyOverlay=36,0,0,0
[ADDON]
DisabledAddons=
[FrameWarp]
FrameGen=0
EOF
  echo "installed; restore list = files not in $R/pre-bin.sha"
  ;;
settings)
  B=${2:?backup dir}
  python3 - "$B/appdata_local/Cyberpunk 2077/UserSettings.json" "$U/AppData/Local/CD Projekt Red/Cyberpunk 2077/UserSettings.json" <<'EOF'
import json, sys
SET = {"/video/display/Resolution": "1920x1080", "/video/display/WindowMode": "Fullscreen",
       "/graphics/raytracing/RayTracing": False, "/graphics/raytracing/RayTracedLocalShadows": False,
       "/graphics/presets/TextureQuality": "Low", "/video/display/VSync": "UI-Settings-Video-QualitySetting-Off",
       "/graphics/presets/QuickPresets": "Low", "/graphics/presets/DLSS_D": False,
       "/graphics/presets/ResolutionScaling": "DLSS", "/graphics/presets/FrameGeneration": "DLSS",
       "/graphics/presets/DLSSFrameGen": True}
d = json.load(open(sys.argv[1])); seen = set()
for g in d["data"]:
    for o in g["options"]:
        n = g["group_name"] + "/" + o["name"]
        if n in SET:
            o["value"] = SET[n]; seen.add(n)
            if o["type"] in ("string_list", "name_list") and SET[n] in o.get("values", []):
                o["index"] = o["values"].index(SET[n])
print("not found:", sorted(set(SET) - seen), file=sys.stderr)
json.dump(d, open(sys.argv[2], "w"), indent=4)
EOF
  ;;
game)
  unset DISPLAY WAYLAND_DISPLAY
  export DISPLAY=$(cat "$R/display")
  export PULSE_SERVER=unix:/nonexistent SDL_AUDIODRIVER=dummy PIPEWIRE_REMOTE=none
  export WINEDLLOVERRIDES="dxgi=n,b;winepulse.drv=d;wineoss.drv=d"
  export ALSA_CONFIG_PATH=$R/alsa-null.conf
  printf 'pcm.!default { type null }\n' > "$R/alsa-null.conf"
  # tag for guard.py / kill (refrakt layer itself stays off: no REFRAKT=1, plus REFRAKT_DISABLE)
  # REUSE-IgnoreStart
  [ -f "$R/refrakt.ini" ] || printf '; SPDX-License-Identifier: MIT-0\n[general]\nenabled = false\n' > "$R/refrakt.ini"
  # REUSE-IgnoreEnd
  export REFRAKT_CONFIG=$R/refrakt.ini REFRAKT_DISABLE=1 DLSSNR_DISABLE=1 PARALLAX_CAP_DISABLE=1
  export STEAM_COMPAT_DATA_PATH=$S/steamapps/compatdata/1091500 STEAM_COMPAT_CLIENT_INSTALL_PATH=$S
  export STEAM_COMPAT_INSTALL_PATH="$G" SteamAppId=1091500 SteamGameId=1091500
  export PROTON_ENABLE_NVAPI=1 WINEDEBUG=${FW_WINEDEBUG:--all} DXVK_LOG_LEVEL=none VKD3D_DEBUG=none
  export PROTON_LOG=${PROTON_LOG:-0}
  cd "$BIN"
  guard_env  # exits 3 unless $R/display is a hidden kwin's Xwayland
  # own scope (not the terminal's cgroup), capped, OOM-preferred, low priority; never the user's display
  exec systemd-run --user --scope -q -p MemoryMax="${FW_MEM:-7G}" choom -n 900 -- nice -n 19 \
    env -u WAYLAND_DISPLAY DISPLAY="$DISPLAY" XDG_RUNTIME_DIR="$R/rt" \
    "$PROTON" waitforexitandrun "$BIN/Cyberpunk2077.exe" --launcher-skip -skipStartScreen -nosound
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
uninstall)
  [ -e "$R/pre-bin.sha" ] || { echo "no pre-bin.sha: nothing installed by us"; exit 1; }
  mkdir -p "$R/removed"
  cd "$BIN"
  find . -type f | sort | while read -r f; do
    grep -qF "  $f" "$R/pre-bin.sha" || { echo "remove $f"; mkdir -p "$R/removed/$(dirname "$f")"; mv "$f" "$R/removed/$f"; }
  done
  find . -mindepth 1 -type d -empty -newer "$R/pre-bin.sha" -print -delete
  sha256sum --quiet -c "$R/pre-bin.sha" && echo "bin/x64 identical to before install"
  mv "$R/pre-bin.sha" "$R/pre-bin.sha.done-$(date +%H%M%S)"
  ;;
esac
