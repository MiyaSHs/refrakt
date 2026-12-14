#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Stock vs injector vs post mode, interleaved, inside a hidden kwin_wayland
# --virtual (never the real session). Muted (the app has no audio; env set anyway).
#
# usage: compare-modes.sh -b BUILD -g GAMESCOPE [-G OLD_GAMESCOPE] [-r ROUNDS]
#                         [-f FRAMES] [-o OUT] [-s "name:app args;..."]
#   BUILD      refrakt build dir (layer, gshook, tests/latency/refrakt-latency-app)
#   GAMESCOPE  patched gamescope with the hook (post mode)
#   OLD_GAMESCOPE  optional second gamescope for a "before" post run (e.g. the installed one)
#   -s         scenarios, default "light:;gpu:--gpu-load 60 --in-flight 3"
# Configs per round, in a rotating order (cancels drift of the shared GPU):
#   stock          app directly on KWin (native Wayland via SDL), no layer
#   inj-off        layer in the app (injector), low_latency = off, effects off
#   inj-auto       injector, low_latency = auto (default), effects off
#   inj-limiter    injector, low_latency = limiter (queue gate), effects off
#   post-off       refrakt run equivalent: gamescope --backend wayland -f + hook, effects off
#   post-preset    same, chain = color_grade, sharpen, vignette (composite)
#   post-off-before  same binary, behaviour before patch 0012 (composite forced, no lead)
#   post-old-off   OLD_GAMESCOPE, effects off, if -G given (no present log: e2e incomplete)
# CFGS="..." env overrides the list; also inj-nv_sleep (NV sleep only, no gate),
# inj-nvnomarkers (auto, no Reflex markers), inj-sm[<fps>][l] (Smooth Motion,
# optional fps cap, l = limiter instead of auto),
# post-off-l<us> (nested lead), e.g. post-off-l3000.
# The app logs per frame t_acquire (input sample) / t_present / t_done (present
# wait = shown). gamescope with patch 0012 logs commit -> parent presented
# (refrakt_present_log=1) to post-<cfg>.gs.log. Analyse with compare_modes.py.
set -u
BUILD="" GS="" GS_OLD="" ROUNDS=3 FRAMES=600 OUT="$PWD/compare-modes"
SCEN="light:;gpu:--gpu-load 60 --in-flight 3"
while getopts "b:g:G:r:f:o:s:" o; do
  case $o in b) BUILD=$OPTARG ;; g) GS=$OPTARG ;; G) GS_OLD=$OPTARG ;; r) ROUNDS=$OPTARG ;;
             f) FRAMES=$OPTARG ;; o) OUT=$OPTARG ;; s) SCEN=$OPTARG ;; *) exit 2 ;; esac
done
[ -n "$BUILD" ] && [ -x "$GS" ] || { echo "usage: $0 -b BUILD -g GAMESCOPE [...]" >&2; exit 2; }
BUILD=$(realpath "$BUILD")
APP="$BUILD/tests/latency/refrakt-latency-app"
HOOK="$BUILD/gshook/librefrakt_gamescope.so"
mkdir -p "$OUT/layer" "$OUT/rt"
chmod 700 "$OUT/rt"
OUT=$(realpath "$OUT")
cp "$BUILD/layer/VkLayer_refrakt_dev.json" "$OUT/layer/"
printf '[general]\nenabled = false\nchain =\nlow_latency = off\n' >"$OUT/off.ini"
printf '[general]\nenabled = false\nchain =\nlow_latency = auto\n' >"$OUT/auto.ini"
printf '[general]\nenabled = false\nchain =\nlow_latency = limiter\n' >"$OUT/limiter.ini"
printf '[general]\nenabled = false\nchain =\nlow_latency = nv_sleep\n' >"$OUT/nv_sleep.ini"
printf '[general]\nenabled = true\norder = auto\nchain = color_grade, sharpen, vignette\n[effect.sharpen]\nstrength = 0.5\n' >"$OUT/preset.ini"
xids() { journalctl -k -b 2>/dev/null | grep -c "NVRM: Xid"; }
X0=$(xids)
W=1920 H=1080
cfgs=${CFGS:-"stock inj-off inj-auto inj-limiter post-off-before post-off post-preset"}
[ -n "$GS_OLD" ] && cfgs="$cfgs post-old-off"

inner="$OUT/inner.sh"
cat >"$inner" <<INNER
set -u
exec >>"$OUT/inner.log" 2>&1
export PULSE_SERVER=unix:/nonexistent SDL_AUDIODRIVER=dummy PIPEWIRE_REMOTE=none
clean=(env -u REFRAKT -u REFRAKT_MODE -u VK_ADD_IMPLICIT_LAYER_PATH -u VK_LOADER_LAYERS_ENABLE -u REFRAKT_CONFIG -u REFRAKT_GS_HOOK)
tmo=\$(( $FRAMES / 15 + 30 ))
run_cfg() {  # cfg scenario-name round app-args...
  local c=\$1 sn=\$2 rd=\$3; shift 3
  local base="$OUT/\$sn.\$c.r\$rd"
  echo "== \$(date +%T) \$sn \$c round \$rd"
  case \$c in
    stock) SDL_VIDEODRIVER=wayland timeout -s KILL \$tmo "\${clean[@]}" "$APP" --sdl --frames $FRAMES --out "\$base.app.csv" --width $W --height $H "\$@" ;;
    inj-*) local ini=\${c#inj-} xe=()
           [ \$ini = nvnomarkers ] && { ini=auto; xe=(REFRAKT_LL_NV_MARKERS=0); }
           # inj-sm[<fps>][l]: NVIDIA Smooth Motion, optional cap <fps> (low_latency auto, l = limiter)
           case \$ini in sm*) local f=\${ini#sm}; ini=auto; xe=(NVPRESENT_ENABLE_SMOOTH_MOTION=1)
             case \$f in *l) ini=limiter; f=\${f%l} ;; esac
             [ -n "\$f" ] && xe+=(REFRAKT_FPS_LIMIT=\$f) ;; esac
           SDL_VIDEODRIVER=wayland timeout -s KILL \$tmo "\${clean[@]}" REFRAKT=1 REFRAKT_MODE=injector \\
             VK_ADD_IMPLICIT_LAYER_PATH="$OUT/layer" VK_LOADER_LAYERS_ENABLE='*refrakt*' REFRAKT_CONFIG="$OUT/\$ini.ini" \\
             REFRAKT_LOG_FILE="\$base.layer.log" REFRAKT_STATS_DIR="$OUT/rt" "\${xe[@]}" \\
             "$APP" --sdl --frames $FRAMES --out "\$base.app.csv" --width $W --height $H "\$@" ;;
    post-*) # post-<off|preset>[-l<lead us>][-before]: -before = behaviour before patch 0012
           # (composite forced, no nested lead on the Wayland backend), same binary
           local gs="$GS" ini=off ge=()
           case \$c in post-preset*) ini=preset ;; esac
           case \$c in *-l[0-9]*) local l=\${c##*-l}; ge+=(gamescope_nested_vblank_lead_us=\${l%%-*}) ;; esac
           case \$c in *-before*) ge+=(gamescope_refrakt_hook_bypass=0 gamescope_nested_vblank_lead_us=0) ;; esac
           [ \$c = post-old-off ] && gs="$GS_OLD"
           env "\${ge[@]}" REFRAKT_GS_HOOK="$HOOK" REFRAKT_CONFIG="$OUT/\$ini.ini" REFRAKT_STATS_DIR="$OUT/rt" \\
             gamescope_refrakt_present_log=1 gamescope_refrakt_output_gbm=1 \\
             "\$gs" --backend wayland -f -W $W -H $H -w $W -h $H -- \\
             "\${clean[@]}" "$APP" --frames $FRAMES --out "\$base.app.csv" --width $W --height $H "\$@" \\
             2>"\$base.gs.log" >/dev/null &
           local pid=\$!
           for i in \$(seq \$(( tmo * 2 ))); do [ -s "\$base.app.csv" ] && break; sleep 0.5; done
           sleep 0.5
           kill -TERM \$pid 2>/dev/null; sleep 1; kill -KILL \$pid 2>/dev/null
           wait \$pid 2>/dev/null ;;
  esac
}
IFS=';' read -r -a scen <<<"$SCEN"
cfgs=($cfgs)
n=\${#cfgs[@]}
for rd in \$(seq $ROUNDS); do
  for s in "\${scen[@]}"; do
    sn=\${s%%:*} args=\${s#*:}
    for k in \$(seq 0 \$((n - 1))); do
      c=\${cfgs[\$(( (k + rd - 1) % n ))]}
      # shellcheck disable=SC2086
      run_cfg \$c \$sn \$rd \$args
      if [ "\$(journalctl -k -b 2>/dev/null | grep -c 'NVRM: Xid')" != "$X0" ]; then echo XID; exit 9; fi
    done
  done
done
echo "== done"
INNER
chmod +x "$inner"
sock="rk-compare-$$"
echo "running in $OUT (inner.log)"
# kwin 6.8 here did not start --exit-with-session scripts (2026-12-14): run the
# clients from outside on its socket instead (no Xwayland needed: the direct app
# is native Wayland, gamescope brings its own Xwayland).
env -u DISPLAY -u WAYLAND_DISPLAY kwin_wayland --virtual --no-lockscreen --no-global-shortcuts \
  --socket "$sock" --width $W --height $H >"$OUT/kwin.log" 2>&1 &
kw=$!
trap 'kill $kw 2>/dev/null; sleep 1; kill -KILL $kw 2>/dev/null' EXIT
for _ in $(seq 100); do [ -S "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/$sock" ] && break; sleep 0.1; done
env -u DISPLAY WAYLAND_DISPLAY="$sock" bash "$inner"
rc=$?
[ "$(xids)" != "$X0" ] && { echo "Xid during the run" >&2; exit 9; }
exit $rc
