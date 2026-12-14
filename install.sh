#!/usr/bin/env bash
# SPDX-License-Identifier: MIT-0
# refrakt installer for Arch Linux and derivatives (CachyOS, EndeavourOS, Manjaro, ...).
#
#   curl -fsSL https://raw.githubusercontent.com/MiyaSHs/refrakt/main/install.sh | bash
#   ./install.sh [options]          (from a clone: builds that clone)
#
# Re-running updates (git pull, rebuild, reinstall). Everything goes into your
# home (~/.local, ~/.config/systemd/user); the only system change is installing
# distro packages with pacman, after one prompt (or --yes). Your refrakt.ini is
# only changed where you say so (beta Mesa, starting look on a first install).
#
# Questions, asked up front (before the long downloads), then the plan is printed.
# Enter takes the default shown in capitals; without a terminal (or with --yes) the
# defaults are used. Only what applies is asked (NVIDIA-only ones not on AMD/Intel).
# Each has a flag (--X / --no-X) and an environment variable (1/0) for unattended use:
#   --mesa-beta      REFRAKT_MESA_BETA      fetch beta Mesa (mesa-git, private copy, the desktop
#                                           keeps its Mesa): faster OpenGL games via Zink; on
#                                           AMD/Intel also its newer RADV/ANV Vulkan driver for
#                                           games launched through refrakt and refraktd  [no]
#   --ai-depth       REFRAKT_AI_DEPTH       AI depth: TensorRT runtime (~3.5 GB, NVIDIA) or the
#                                           Vulkan backend (AMD/Intel, experimental) + refraktd [yes]
#   --nvidia-files   REFRAKT_NVIDIA_FILES   NVIDIA: look for DLSS / DLSS 5 / Frame Warp files in
#                                           your games and ~/Downloads, keep a copy          [yes]
#   --shader-packs   REFRAKT_SHADER_PACKS   third-party ReShade shader packs (CRCGI, curated
#                                           prod80 / Insane / brussell / FXShaders)  [no; yes if installed]
#   --look NAME      REFRAKT_LOOK           first install: None, Natural, Bodycam, Cinematic,
#                                           Performance                                  [Natural]
#   --gamescope      REFRAKT_BUILD_GAMESCOPE  build the patched gamescope                [yes]
#   --home-key       REFRAKT_HOME_KEY       KDE Plasma: Home opens refrakt-panel          [yes]
# After a package (PKGBUILD) install, `refrakt setup` asks the same questions.
#
# Options:
#   -y, --yes          no questions: the defaults (plus flags / env); pacman --noconfirm
#   -n, --dry-run      print the plan and what would be done, change nothing
#   --uninstall        remove refrakt (keeps models, config edits, packages; see --purge)
#   --purge            with --uninstall: also models, the source clone, gamescope build cache
#                      and ~/.config/refrakt (refrakt.ini + your presets)
#   --no-gamescope     = --gamescope answered no (installs stock gamescope instead)
#   --rebuild-gamescope  rebuild the patched gamescope even if it is up to date
#   --no-model         do not download the default depth model
#   --no-trt           no TensorRT runtime: refraktd uses ONNX Runtime's CUDA provider
#   --no-deps          do not install packages (you installed them yourself; also the
#                      way to try this script on a non-Arch distro)
#   --no-service       do not enable/start the refraktd user service
#   --no-shortcut      = --no-home-key
#   --src DIR          source checkout (default ~/.local/src/refrakt, or this clone)
#   --repo URL         git URL to clone (default https://github.com/MiyaSHs/refrakt.git)
#   --branch NAME      branch to clone/track (default main)
#   -j, --jobs N       build jobs (default: by CPU count and free memory)
#   -h, --help
#
# Environment: REFRAKT_REPO, REFRAKT_BRANCH, REFRAKT_SRC (same as the options).

# Everything is inside main(), called on the last line, so a truncated
# `curl | bash` download runs nothing.
main() {
set -euo pipefail

# ---------------------------------------------------------------- settings
local REPO="${REFRAKT_REPO:-https://github.com/MiyaSHs/refrakt.git}"
local BRANCH="${REFRAKT_BRANCH:-main}"
local SRC="${REFRAKT_SRC:-}"
local YES=0 DRY=0 UNINSTALL=0 PURGE=0 NO_GS=0 REBUILD_GS=0 NO_MODEL=0 NO_TRT=0
local NO_DEPS=0 NO_SERVICE=0 NO_SHORTCUT=0 JOBS=""
local SETUP_FLAGS=()   # question answers given as flags, passed on to `refrakt setup`

while [ $# -gt 0 ]; do
  case "$1" in
    -y|--yes) YES=1 ;;
    -n|--dry-run) DRY=1 ;;
    --uninstall) UNINSTALL=1 ;;
    --purge) PURGE=1 ;;
    --no-gamescope) SETUP_FLAGS+=(--no-gamescope) ;;
    --rebuild-gamescope) REBUILD_GS=1 ;;
    --no-model) NO_MODEL=1 ;;
    --no-trt) NO_TRT=1 ;;
    --no-deps) NO_DEPS=1 ;;
    --no-service) NO_SERVICE=1 ;;
    --no-shortcut) SETUP_FLAGS+=(--no-home-key) ;;
    --mesa-beta|--no-mesa-beta|--ai-depth|--no-ai-depth|--nvidia-files|--no-nvidia-files|\
    --shader-packs|--no-shader-packs|--gamescope|--home-key|--no-home-key) SETUP_FLAGS+=("$1") ;;
    --look) SETUP_FLAGS+=(--look "${2:-}"); shift ;;
    --look=*) SETUP_FLAGS+=("$1") ;;
    --src) SRC="$2"; shift ;;
    --src=*) SRC="${1#*=}" ;;
    --repo) REPO="$2"; shift ;;
    --repo=*) REPO="${1#*=}" ;;
    --branch) BRANCH="$2"; shift ;;
    --branch=*) BRANCH="${1#*=}" ;;
    -j|--jobs) JOBS="$2"; shift ;;
    -j*) JOBS="${1#-j}" ;;
    --jobs=*) JOBS="${1#*=}" ;;
    -h|--help) usage; return 0 ;;
    *) err "unknown option: $1 (see --help)"; return 2 ;;
  esac
  shift
done

local XDG_DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
local XDG_CONF="${XDG_CONFIG_HOME:-$HOME/.config}"
local XDG_CACHE="${XDG_CACHE_HOME:-$HOME/.cache}"
local BIN="$HOME/.local/bin"
local LIBDIR="$HOME/.local/lib/refrakt"
local SHARE="$XDG_DATA/refrakt"
local VENV="$SHARE/venv"                 # pip ONNX Runtime + TensorRT (refraktd looks here)
local GS_PREFIX="$LIBDIR/gamescope"
local GS_SHA_FILE="$GS_PREFIX/.installer-patches.sha256"

if [ "$(id -u)" = 0 ]; then
  err "run this as your normal user, not root (it installs into your home and uses sudo only for pacman)"
  return 1
fi

# Where the script lives: a clone is used as the source unless --src is given.
local SELF_DIR=""
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
  SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
local FROM_CLONE=0
if [ -z "$SRC" ] && [ -n "$SELF_DIR" ] && [ -f "$SELF_DIR/meson.build" ] && [ -f "$SELF_DIR/cli/refrakt.py" ]; then
  SRC="$SELF_DIR"
  FROM_CLONE=1
fi
[ -n "$SRC" ] || SRC="$HOME/.local/src/refrakt"
local BUILD="$SRC/build-install"

[ "$DRY" = 1 ] && say "dry run: nothing is changed"

if [ "$UNINSTALL" = 1 ]; then
  do_uninstall
  return
fi

# ---------------------------------------------------------------- 1. system checks
step "System"
local DISTRO_OK=0 DISTRO_NAME="unknown"
if [ -r /etc/os-release ]; then
  # shellcheck disable=SC1091
  local ID="" ID_LIKE="" PRETTY_NAME=""
  eval "$(grep -E '^(ID|ID_LIKE|PRETTY_NAME)=' /etc/os-release)"
  DISTRO_NAME="${PRETTY_NAME:-$ID}"
  case " $ID $ID_LIKE " in
    *" arch "*|*" archlinux "*|*" cachyos "*|*" endeavouros "*|*" manjaro "*|*" garuda "*|*" artix "*) DISTRO_OK=1 ;;
  esac
fi
command -v pacman >/dev/null 2>&1 || DISTRO_OK=0
if [ "$DISTRO_OK" = 1 ]; then
  ok "distro: $DISTRO_NAME (Arch family)"
elif [ "$NO_DEPS" = 1 ]; then
  warn "distro: $DISTRO_NAME is not supported yet; continuing because of --no-deps"
else
  unsupported_distro "$DISTRO_NAME"
  return 1
fi

local KREL
KREL="$(uname -r)"
ok "kernel: $KREL"
case "$KREL" in
  [0-5].*|6.[0-5].*) warn "kernel older than 6.6: untested; gamescope and the NVIDIA driver may need a newer one" ;;
esac

# NVIDIA GPU (PCI vendor 0x10de, display class 0x03xxxx) + driver
local NVIDIA=0 DRIVER="" DRIVER_MAJOR=0 GPU_NAME="" OTHER_GPU="none"
local d
for d in /sys/bus/pci/devices/*; do
  [ -r "$d/vendor" ] || continue
  case "$(cat "$d/class" 2>/dev/null)" in 0x03*) ;; *) continue ;; esac
  case "$(cat "$d/vendor")" in
    0x10de) NVIDIA=1 ;;
    0x1002) [ "$OTHER_GPU" != none ] || OTHER_GPU=amd ;;
    0x8086) [ "$OTHER_GPU" != none ] || OTHER_GPU=intel ;;
  esac
done
case "${REFRAKT_GPU_VENDOR:-}" in   # QA / tests: pretend an AMD / Intel / no GPU (as `refrakt gpu`)
  amd|intel|none) NVIDIA=0; OTHER_GPU="$REFRAKT_GPU_VENDOR"; say "(GPU mocked: $OTHER_GPU)" ;;
esac
if [ "$NVIDIA" = 1 ]; then
  if [ -r /proc/driver/nvidia/version ]; then
    # "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  620.85.02  Release Build ..."
    DRIVER="$(head -1 /proc/driver/nvidia/version | grep -oE '\b[0-9]{3,}\.[0-9]+(\.[0-9]+)?\b' | head -1 || true)"
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
    [ -n "$DRIVER" ] || DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
  fi
  DRIVER_MAJOR="${DRIVER%%.*}"; [[ "$DRIVER_MAJOR" =~ ^[0-9]+$ ]] || DRIVER_MAJOR=0
  if [ -n "$DRIVER" ] && [ ! -e /dev/nvidiactl ]; then
    # /sys and /proc show the host's GPU inside containers; the device nodes tell if it is usable
    warn "NVIDIA GPU visible but /dev/nvidiactl is missing (container without GPU access?): GPU parts are skipped"
    NVIDIA=0
  elif [ -z "$DRIVER" ]; then
    warn "NVIDIA GPU found but the NVIDIA driver is not loaded (nouveau?). Install nvidia-open (or your distro's NVIDIA driver), reboot, re-run. Depth (refraktd) needs it."
    NVIDIA=0
  else
    ok "GPU: ${GPU_NAME:-NVIDIA} (driver $DRIVER)"
    if [ "$DRIVER_MAJOR" -lt 580 ]; then
      warn "NVIDIA driver $DRIVER is older than 580: CUDA 13 (depth) needs >= 580. Update the driver for depth effects."
    fi
  fi
else
  say "no NVIDIA GPU: no CUDA/TensorRT download; AI depth uses refraktd's Vulkan backend"
  say "(enabled when the GPU has cooperative matrix; checked after the build)"
fi

# Vulkan ICDs (no Vulkan instance is created here)
local icds
icds="$(ls /usr/share/vulkan/icd.d/*.json /etc/vulkan/icd.d/*.json 2>/dev/null | xargs -r -n1 basename | tr '\n' ' ' || true)"
if [ -n "$icds" ]; then ok "Vulkan drivers: $icds"; else warn "no Vulkan driver (ICD) found; refrakt needs one at run time (nvidia-utils, vulkan-radeon, vulkan-intel)"; fi

local NJOBS="$JOBS"
if [ -z "$NJOBS" ]; then
  local ncpu memk
  ncpu="$(nproc 2>/dev/null || echo 2)"
  memk="$(awk '/MemAvailable/ {print $2}' /proc/meminfo 2>/dev/null || echo 4000000)"
  NJOBS=$(( memk / 1500000 ))            # ~1.5 GB per C++ job
  [ "$NJOBS" -gt "$ncpu" ] && NJOBS="$ncpu"
  [ "$NJOBS" -lt 1 ] && NJOBS=1
fi

# ---------------------------------------------------------------- 2. depth runtime present?
# refraktd dlopen()s ONNX Runtime. TensorRT needs an ONNX Runtime built with
# the TensorRT provider plus TensorRT itself (libnvinfer 10).
local ORT_LIB="" TRT_OK=0 DEPTH_RT="none"
if [ "$NVIDIA" = 1 ]; then
  ORT_LIB="$(find_ort)"
  if [ -n "$ORT_LIB" ] && [ -e "$(dirname "$ORT_LIB")/libonnxruntime_providers_tensorrt.so" ] && have_trt_libs "$ORT_LIB"; then
    TRT_OK=1
  fi
fi
local GPUV="$OTHER_GPU"
[ "$NVIDIA" = 1 ] && GPUV=nvidia

# ---------------------------------------------------------------- 3. source
# Before the questions: `refrakt setup` (cli/refrakt_setup.py) asks them. A fresh machine
# may lack git / python to get there: those two first, with their own prompt.
step "Source"
if [ "$NO_DEPS" = 0 ] && [ "$DRY" = 0 ]; then
  local BOOT=()
  { [ "$FROM_CLONE" = 1 ] || command -v git >/dev/null 2>&1; } || BOOT+=(git)
  command -v python3 >/dev/null 2>&1 || BOOT+=(python)
  if [ "${#BOOT[@]}" -gt 0 ]; then
    say "the installer needs ${BOOT[*]} first: sudo pacman -S --needed ${BOOT[*]}"
    confirm "Continue?" || { err "aborted"; return 1; }
    local bflags=(--needed); [ "$YES" = 1 ] && bflags+=(--noconfirm)
    pac_install "${bflags[@]}" "${BOOT[@]}" || { err "pacman failed"; return 1; }
  fi
fi
if [ "$FROM_CLONE" = 1 ]; then
  ok "using this clone: $SRC (not pulled; it is your working tree)"
elif [ -d "$SRC/.git" ]; then
  if [ -n "$(git -C "$SRC" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
    warn "$SRC has local changes: not updating it, building it as it is"
  else
    run git -C "$SRC" fetch --quiet origin "$BRANCH" || { err "git fetch failed (offline? private repo: run 'gh auth login' or pass --repo git@github.com:MiyaSHs/refrakt.git)"; return 1; }
    run git -C "$SRC" checkout --quiet "$BRANCH"
    run git -C "$SRC" merge --quiet --ff-only "origin/$BRANCH" || { err "$SRC has diverged from origin/$BRANCH; fix it or remove it and re-run"; return 1; }
    ok "updated $SRC ($(git -C "$SRC" rev-parse --short HEAD 2>/dev/null || echo ?))"
  fi
elif [ -e "$SRC" ] && [ -n "$(ls -A "$SRC" 2>/dev/null)" ]; then
  err "$SRC exists and is not a git checkout; move it away or pass --src"
  return 1
else
  run mkdir -p "$(dirname "$SRC")"
  run git clone --branch "$BRANCH" "$REPO" "$SRC" || {
    err "git clone failed. If the repository is private: 'gh auth login' (HTTPS) or --repo git@github.com:MiyaSHs/refrakt.git"
    return 1
  }
fi

# ---------------------------------------------------------------- 4. questions + plan
step "Questions"
ANSWERS_FILE="$(mktemp "${TMPDIR:-/tmp}/refrakt-setup.XXXXXX")"
trap 'rm -f "$ANSWERS_FILE"' EXIT
local sargs=(setup --installer --ask-only --answers-out "$ANSWERS_FILE" --gpu "$GPUV")
[ "$TRT_OK" = 1 ] && sargs+=(--trt-present)
[ "$YES" = 1 ] && sargs+=(--yes)
[ "$DRY" = 1 ] && sargs+=(--dry-run)
sargs+=("${SETUP_FLAGS[@]}")
if [ -f "$SRC/cli/refrakt.py" ] && command -v python3 >/dev/null 2>&1; then
  python3 "$SRC/cli/refrakt.py" "${sargs[@]}" || { err "refrakt setup failed (see above)"; return 1; }
else
  # dry run of a curl | bash install: nothing cloned yet, so the defaults
  say "(dry run: no source yet, so no questions; the defaults are shown)"
  printf 'gpu=%s\nmesa_beta=0\nai_depth=%s\nnvidia_files=%s\nshader_packs=0\nlook=%s\ngamescope=1\nhome_key=1\n' \
    "$GPUV" "$([ "$GPUV" = none ] && echo 0 || echo 1)" "$NVIDIA" \
    "$([ -f "$XDG_CONF/refrakt/refrakt.ini" ] || echo Natural)" > "$ANSWERS_FILE"
  sed 's/^/      /' "$ANSWERS_FILE"
fi
local A_MESA=0 A_AI=0 A_GS=1 A_HOME=1 k v
while IFS='=' read -r k v; do
  case "$k" in
    mesa_beta) A_MESA="$v" ;;
    ai_depth) A_AI="$v" ;;
    gamescope) A_GS="$v" ;;
    home_key) A_HOME="$v" ;;
  esac
done < "$ANSWERS_FILE"
[ "$A_GS" = 1 ] || NO_GS=1
[ "$A_HOME" = 1 ] || NO_SHORTCUT=1
if [ "$A_AI" != 1 ]; then
  NO_MODEL=1
  NO_SERVICE=1
fi
say "installer: build in $BUILD, install into ~/.local$([ "$NO_GS" = 1 ] || echo ', patched gamescope')$([ "$NO_MODEL" = 1 ] || echo ', depth model')"

# depth runtime from the answer
if [ "$NVIDIA" = 1 ] && [ "$A_AI" = 1 ]; then
  if [ "$TRT_OK" = 1 ]; then
    ok "TensorRT: found (ONNX Runtime $ORT_LIB)"
    DEPTH_RT="present"
  elif [ "$NO_TRT" = 1 ]; then
    say "TensorRT: skipped (--no-trt); refraktd uses the CUDA provider of ONNX Runtime"
    DEPTH_RT="cuda"
  else
    say "TensorRT: not found; installing the pip runtime (onnxruntime-gpu + tensorrt-cu13-libs, ~3.5 GB) in $VENV"
    say "  (Arch's onnxruntime-cuda has no TensorRT provider, and the AUR TensorRT provider package"
    say "   does not match the AUR tensorrt version, so an AUR helper cannot provide a working one yet)"
    DEPTH_RT="trt"
  fi
elif [ "$NVIDIA" = 1 ]; then
  say "AI depth: off (your answer); later: re-run with --ai-depth"
fi

# ---------------------------------------------------------------- 5. packages
local PKGS=(base-devel git meson ninja python pkgconf curl glslang shaderc vulkan-headers
            vulkan-icd-loader libpng zlib qt6-base qt6-declarative layer-shell-qt gamescope)
# gamescope soft fork build (tools/gamescope-softfork/softfork.py REQUIRED_PKGS + Arch makedepends)
[ "$NO_GS" = 1 ] || PKGS+=(cmake glm benchmark wayland wayland-protocols libx11 libxcb libxdamage
            libxcomposite libxcursor libxrender libxext libxfixes libxxf86vm libxtst libxres libxmu
            libxi libxkbcommon libdrm libcap sdl2 pixman systemd-libs libinput seatd hwdata libei
            libdisplay-info libliftoff mesa xorg-xwayland libdecor luajit lcms2 libavif libpipewire
            xcb-util-wm xcb-util-errors xcb-util-renderutil)
case "$DEPTH_RT" in
  trt) PKGS+=(uv) ;;
  cuda) PKGS+=(onnxruntime-cuda) ;;   # pulls cuda + cudnn
esac
# beta Mesa: tools/zink/fetch-mesa-dev.sh (bsdtar from libarchive); on AMD/Intel vulkaninfo
# checks its Vulkan driver before refrakt uses it
if [ "$A_MESA" = 1 ]; then
  PKGS+=(libarchive)
  case "$GPUV" in amd|intel) PKGS+=(vulkan-tools) ;; esac
fi

local MISSING=()
if [ "$NO_DEPS" = 0 ]; then
  step "Packages"
  local m
  # pacman -T prints the dependencies that are not satisfied (virtual names count: sdl2 <- sdl2-compat)
  while IFS= read -r m; do
    [ -n "$m" ] || continue
    case "$m" in sdl2) m=sdl2-compat ;; esac
    MISSING+=("$m")
  done < <(pacman -T "${PKGS[@]}" 2>/dev/null || true)
fi

local PIP_PLAN=0
if [ "$DEPTH_RT" = trt ]; then PIP_PLAN=1; fi

if [ "$NO_DEPS" = 0 ]; then
  if [ "${#MISSING[@]}" = 0 ]; then ok "all packages present"; fi
fi
if [ "${#MISSING[@]}" -gt 0 ] || [ "$PIP_PLAN" = 1 ]; then
  echo
  if [ "${#MISSING[@]}" -gt 0 ]; then
    say "These packages will be installed with: sudo pacman -S --needed"
    echo "${MISSING[*]}" | fold -s -w 86 | sed 's/^/      /'
  fi
  if [ "$PIP_PLAN" = 1 ]; then
    say "TensorRT runtime (user-local, no sudo): onnxruntime-gpu[cuda,cudnn] + tensorrt-cu13-libs into $VENV"
  fi
  if ! confirm "Continue?"; then
    if [ "$PIP_PLAN" = 1 ] && [ "${#MISSING[@]}" -gt 0 ]; then
      err "nothing installed. Re-run with --no-deps if you install the packages yourself, or --no-trt to skip TensorRT."
    else
      err "aborted"
    fi
    return 1
  fi
  if [ "${#MISSING[@]}" -gt 0 ]; then
    local pflags=(--needed)
    [ "$YES" = 1 ] && pflags+=(--noconfirm)
    if ! pac_install "${pflags[@]}" "${MISSING[@]}"; then
      err "pacman failed. If it could not find a package or a mirror returned 404, update first:"
      err "  sudo pacman -Syu     (Arch does not support partial upgrades)  then re-run this script"
      return 1
    fi
  fi
fi

# ---------------------------------------------------------------- 6. build
step "Build ($NJOBS jobs)"
if [ -f "$BUILD/build.ninja" ]; then
  say "build dir exists ($BUILD): incremental build"
else
  run meson setup "$BUILD" "$SRC" -Dtests=false -Dml=disabled -Dmotion_eval=disabled
fi
run nice -n 10 meson compile -C "$BUILD" -j "$NJOBS" || { err "build failed (see above). Report it with the output of: meson setup --reconfigure $BUILD"; return 1; }

# ---------------------------------------------------------------- 7. install
step "Install into ~/.local"
# third-party shader packs: only when asked for (`refrakt setup` runs `refrakt shaders update`)
local iargs=(install --build-dir "$BUILD" --no-shaders)
[ "$NO_SHORTCUT" = 1 ] && iargs+=(--no-shortcut)
# refrakt install writes refrakt.ini only when none exists
if [ "$DRY" = 1 ]; then
  say "+ python3 $SRC/cli/refrakt.py ${iargs[*]}   (its plan, from refrakt install --dry-run:)"
  python3 "$SRC/cli/refrakt.py" "${iargs[@]}" --dry-run 2>&1 | sed 's/^/      /' || true
else
  run python3 "$SRC/cli/refrakt.py" "${iargs[@]}"
fi
local REFRAKT="$BIN/refrakt"
[ "$DRY" = 1 ] && [ ! -x "$REFRAKT" ] && REFRAKT="python3 $SRC/cli/refrakt.py"

# ---------------------------------------------------------------- 8. TensorRT runtime (pip)
if [ "$DEPTH_RT" = trt ]; then
  step "TensorRT runtime"
  if install_trt_venv; then
    ok "ONNX Runtime + TensorRT in $VENV (engine cache: ~/.cache/refrakt/trt, first start builds it: ~1 min)"
  else
    warn "TensorRT runtime install failed; falling back to the CUDA path (onnxruntime-cuda via pacman)"
    DEPTH_RT="cuda"
    if [ "$NO_DEPS" = 0 ] && ! pacman -T onnxruntime-cuda >/dev/null 2>&1; then
      if confirm "Install onnxruntime-cuda (+ cuda, cudnn) with sudo pacman?"; then
        local pflags=(--needed); [ "$YES" = 1 ] && pflags+=(--noconfirm)
        pac_install "${pflags[@]}" onnxruntime-cuda || warn "pacman failed; depth stays off until ONNX Runtime is installed"
      fi
    fi
  fi
fi
[ "$DEPTH_RT" = cuda ] && say "refraktd will use ONNX Runtime's CUDA provider (no TensorRT; depth is slower but works)"

# ---------------------------------------------------------------- 9. patched gamescope
if [ "$NO_GS" = 1 ]; then
  say "patched gamescope: skipped (your answer / --no-gamescope); refrakt run uses /usr/bin/gamescope"
else
  step "Patched gamescope (soft fork)"
  if [ "$REBUILD_GS" = 0 ] && gamescope_up_to_date; then
    ok "patched gamescope is up to date ($GS_PREFIX)"
  else
    say "building the newest gamescope release + refrakt's patches (a few minutes)"
    local gsrc=0
    run nice -n 10 $REFRAKT gamescope update -j "$NJOBS" || gsrc=$?
    if [ "$gsrc" = 0 ]; then
      [ "$DRY" = 1 ] || patches_sha > "$GS_SHA_FILE" 2>/dev/null || true
      [ "$DRY" = 1 ] || ok "patched gamescope installed"
    else
      warn "patched gamescope not built (exit $gsrc); refrakt run uses the stock gamescope. Retry: refrakt gamescope update"
    fi
  fi
fi

# ---------------------------------------------------------------- 10. depth model
if [ "$NO_MODEL" = 1 ]; then
  say "depth model: skipped (AI depth off / --no-model); later: refrakt-fetch-model"
else
  step "Depth model"
  run "$BIN/refrakt-fetch-model" || warn "model download failed; retry later: refrakt-fetch-model"
fi

# ---------------------------------------------------------------- 11. the rest of the answers
# beta Mesa (fetch + [zink] mesa_dir, AMD/Intel Vulkan drop-in for refraktd), starting look,
# shader packs, NVIDIA files: `refrakt setup` (the same code as a package install's).
step "Your choices"
local aargs=(setup --installer --apply-answers "$ANSWERS_FILE")
[ "$DRY" = 1 ] && aargs+=(--dry-run)
if [ "$DRY" = 1 ] && [ ! -f "$SRC/cli/refrakt.py" ]; then
  say "(dry run: no source yet) + refrakt ${aargs[*]}"
else
  $REFRAKT "${aargs[@]}" || warn "some of your choices were not applied (see above); retry: refrakt setup"
fi

# ---------------------------------------------------------------- 12. refraktd service
# Without the CUDA route (no NVIDIA GPU / driver, or no ONNX Runtime) refraktd runs its own
# Vulkan backend: enabled when the GPU has cooperative matrix ("vulkan-coopmat"); the plain
# FMA path is several times slower, so there the service stays off (the user's choice).
local VK_PATH=""
if [ "$DRY" = 0 ] && { [ "$NVIDIA" = 0 ] || [ -z "$(find_ort)" ]; } && [ -x "$BIN/refraktd" ] && [ "$A_AI" = 1 ]; then
  # refrakt gpu: refraktd --providers, with the beta Mesa driver when its drop-in is there
  VK_PATH="$("$REFRAKT" gpu --json 2>/dev/null | python3 -c '
import json, sys
try:
    p = json.load(sys.stdin).get("ai_depth_provider") or ""
except Exception:
    sys.exit(0)
print(p if p.startswith("vulkan") else "")
' || true)"
fi
if [ "$A_AI" = 1 ] && { [ "$NVIDIA" = 0 ] || { [ "$DRY" = 0 ] && [ -z "$(find_ort)" ]; }; }; then
  case "$VK_PATH" in
    vulkan-coopmat*) ok "AI depth: Vulkan with cooperative matrix ($VK_PATH)"
                     [ "$NVIDIA" = 0 ] && say "  experimental on AMD/Intel: untested hardware" ;;
    vulkan-fma) warn "AI depth: available (slow): this GPU has no cooperative matrix, only the plain Vulkan path"
                [ "$NO_SERVICE" = 1 ] || run $REFRAKT gpu --measure | grep -E '^AI depth' || true
                say "  off by default; to use it anyway: systemctl --user enable --now refraktd" ;;
    *) [ "$DRY" = 1 ] || warn "AI depth: unavailable (no Vulkan 1.3 GPU with fp16 compute, and no CUDA route)" ;;
  esac
fi
if [ "$A_AI" != 1 ]; then
  say "AI depth / refraktd: off (your answer); later: refrakt setup --ai-depth, or re-run with --ai-depth"
elif [ "$NVIDIA" = 0 ] && [ "$DRY" = 1 ]; then
  say "refraktd service: decided after the build (Vulkan cooperative matrix check: refraktd --providers)"
elif [ "$NVIDIA" = 0 ] && [ "${VK_PATH#vulkan-coopmat}" = "$VK_PATH" ]; then
  say "refraktd service: not enabled (no Vulkan cooperative matrix on this GPU)"
elif [ "$NO_SERVICE" = 1 ]; then
  say "refraktd service: skipped (--no-service); later: systemctl --user enable --now refraktd"
elif ! systemctl --user show-environment >/dev/null 2>&1; then
  say "refraktd service: skipped (no systemd user session here); later: systemctl --user enable --now refraktd"
elif [ "$NVIDIA" = 1 ] && [ "$DRY" = 0 ] && [ -z "$(find_ort)" ] && [ "${VK_PATH#vulkan-coopmat}" = "$VK_PATH" ]; then
  warn "refraktd service: not enabled, no ONNX Runtime found (install onnxruntime-cuda or re-run without --no-trt)"
else
  step "refraktd (systemd user service)"
  run systemctl --user daemon-reload
  if systemctl --user is-active --quiet refraktd 2>/dev/null; then
    run systemctl --user restart refraktd   # pick up the new binary
  else
    run systemctl --user enable --now refraktd
  fi
fi

# ---------------------------------------------------------------- 13. next steps
step "Done"
cat <<EOF
refrakt is installed. Next steps:

  Steam: game Properties -> Launch Options:
      refrakt run -- %command%

  Any other game or app:
      refrakt run -- <command>          e.g. refrakt run -- flatpak run org.vinegarhq.Sober

  Quick settings panel: press Home (KDE shortcut set by the installer),
  or run 'refrakt-panel' (bind it to a key in your desktop's shortcut settings).

  Useful: refrakt status · refrakt effects · refrakt preset · refrakt depth-model
  Update: re-run this installer.   Remove: install.sh --uninstall
EOF
case ":$PATH:" in
  *":$BIN:"*) ;;
  *) echo; warn "$BIN is not in your PATH; add it (fish: fish_add_path ~/.local/bin; bash/zsh: export PATH=\"\$HOME/.local/bin:\$PATH\")" ;;
esac
}

# ==================================================================== helpers
# (they read main's locals through bash dynamic scoping)

usage() { sed -n '3,/^$/{s/^# \{0,1\}//;p}' "${BASH_SOURCE[0]}" 2>/dev/null || echo "see https://github.com/MiyaSHs/refrakt#install-arch"; }

if [ -t 1 ]; then _B=$'\e[1m'; _G=$'\e[32m'; _Y=$'\e[33m'; _R=$'\e[31m'; _N=$'\e[0m'; else _B=; _G=; _Y=; _R=; _N=; fi
step() { printf '\n%s==> %s%s\n' "$_B" "$1" "$_N"; }
say()  { printf '    %s\n' "$*"; }
ok()   { printf '  %sok%s  %s\n' "$_G" "$_N" "$*"; }
warn() { printf '  %s!!%s  %s\n' "$_Y" "$_N" "$*" >&2; }
err()  { printf '%srefrakt install: %s%s\n' "$_R" "$*" "$_N" >&2; }

# run CMD...: print it; execute unless --dry-run
run() {
  printf '    %s+ %s%s\n' "$_B" "$*" "$_N"
  [ "${DRY:-0}" = 1 ] && return 0
  "$@"
}

# pac_install ARGS...: sudo pacman -S ARGS. Without --yes pacman's own questions
# (conflicts, provider choice) go to the terminal: under `curl | bash` stdin is the script.
pac_install() {
  if [ "${YES:-0}" = 0 ] && [ "${DRY:-0}" = 0 ] && { : </dev/tty; } 2>/dev/null; then
    printf '    %s+ sudo pacman -S %s%s\n' "$_B" "$*" "$_N"
    sudo pacman -S "$@" </dev/tty
  else
    run sudo pacman -S "$@"
  fi
}

# confirm QUESTION: yes with --yes, else ask on the terminal (works under curl | bash)
confirm() {
  [ "${YES:-0}" = 1 ] && return 0
  [ "${DRY:-0}" = 1 ] && { say "$1 [dry run: assuming yes]"; return 0; }
  local a
  if ! { exec 3</dev/tty; } 2>/dev/null; then
    err "no terminal to ask '$1': re-run with --yes"
    return 1
  fi
  printf '%s [Y/n] ' "$1" >/dev/tty
  read -r a <&3 || a=n
  exec 3<&-
  case "$a" in ""|y|Y|yes|Yes) return 0 ;; *) return 1 ;; esac
}

unsupported_distro() {
  err "$1 is not supported by this installer yet (Arch Linux family only)."
  cat >&2 <<'EOF'

Manual install (any distro):
  1. Install: git, meson (>= 1.1), ninja, a C++20 compiler, pkg-config, python3,
     glslang (glslangValidator) or shaderc (glslc), Vulkan headers + loader,
     Qt 6 (base + declarative), libpng; for depth: NVIDIA driver >= 580 and
     ONNX Runtime with CUDA (or pip onnxruntime-gpu in ~/.local/share/refrakt/venv),
     or on AMD/Intel a Vulkan 1.3 driver with cooperative matrix (refraktd --providers);
     for the patched gamescope: gamescope's own build dependencies.
  2. git clone https://github.com/MiyaSHs/refrakt.git && cd refrakt
     meson setup build && meson compile -C build
     python3 cli/refrakt.py install --build-dir build
  3. refrakt gamescope update            (optional: patched gamescope)
     refrakt-fetch-model                 (depth model)
     systemctl --user enable --now refraktd
  Or, once the dependencies are installed: ./install.sh --no-deps
EOF
}

# ONNX Runtime refraktd would load (same search order as daemon/src/engine.cpp ortLibCandidates)
find_ort() {
  local f
  for f in "${REFRAKT_ORT_LIB:-}" \
           "$XDG_DATA"/refrakt/ort/libonnxruntime.so* "$XDG_DATA"/refrakt/ort/lib/libonnxruntime.so* \
           "$HOME"/.local/share/refrakt/venv/lib/python3*/site-packages/onnxruntime/capi/libonnxruntime.so* \
           "$HOME"/.local/share/dlssnr/depthenv/lib/python3*/site-packages/onnxruntime/capi/libonnxruntime.so*; do
    [ -n "$f" ] && [ -e "$f" ] && { echo "$f"; return; }
  done
  f="$(ldconfig -p 2>/dev/null | awk '/libonnxruntime\.so\.1 / {print $NF; exit}')"
  [ -n "$f" ] && echo "$f"
  return 0
}

# have_trt_libs ORT_LIB: libnvinfer 10 where refraktd looks (engine.cpp preloadCudaLibs)
have_trt_libs() {
  local site f
  site="$(dirname "$(dirname "$(dirname "$1")")")"
  for f in "${REFRAKT_TRT_LIBS:-/nonexistent}"/libnvinfer.so.10* "$site"/tensorrt_libs/libnvinfer.so.10* \
           "$HOME"/.cache/refrakt/trt-venv/lib/python3*/site-packages/tensorrt_libs/libnvinfer.so.10*; do
    [ -e "$f" ] && return 0
  done
  ldconfig -p 2>/dev/null | grep -q 'libnvinfer\.so\.10 '
}

install_trt_venv() {
  command -v uv >/dev/null 2>&1 || [ "$DRY" = 1 ] || { warn "uv not found"; return 1; }
  # Python 3.12 (uv-managed): the CUDA 13 / TensorRT 10 wheels refraktd is tested with
  [ -x "$VENV/bin/python" ] || run uv venv -q -p 3.12 "$VENV" || return 1
  # ONNX Runtime's TensorRT provider links libnvinfer.so.10: stay on TensorRT 10.
  run uv pip install -q -p "$VENV/bin/python" "onnxruntime-gpu[cuda,cudnn]>=1.23" nvidia-cublas \
      "tensorrt-cu13-libs>=10,<11" || return 1
  [ "$DRY" = 1 ] || touch "$VENV/.refrakt-installer"
}

patches_sha() {
  cat "$SRC"/patches/gamescope/*.patch 2>/dev/null | sha256sum | cut -d' ' -f1
}

# True when the installed patched build is the newest upstream tag with the current patch set.
gamescope_up_to_date() {
  [ -x "$GS_PREFIX/bin/gamescope" ] && [ -f "$GS_SHA_FILE" ] || return 1
  [ "$(cat "$GS_SHA_FILE")" = "$(patches_sha)" ] || return 1
  local state newest
  state="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("tag",""))' "$GS_PREFIX/refrakt-softfork.json" 2>/dev/null)" || return 1
  newest="$(git ls-remote --tags --refs https://github.com/ValveSoftware/gamescope.git 2>/dev/null \
            | sed -n 's#.*refs/tags/##p' | grep -E '^[0-9]+\.[0-9]+(\.[0-9]+)?$' | sort -V | tail -1)"
  [ -n "$newest" ] && [ "$state" = "$newest" ]
}

do_uninstall() {
  step "Uninstall"
  if command -v systemctl >/dev/null 2>&1 && systemctl --user show-environment >/dev/null 2>&1 \
     && [ -f "$XDG_CONF/systemd/user/refraktd.service" ]; then
    run systemctl --user disable --now refraktd || true
  fi
  local cli=""
  if [ -x "$BIN/refrakt" ]; then cli="$BIN/refrakt"
  elif [ -f "$SRC/cli/refrakt.py" ]; then cli="python3 $SRC/cli/refrakt.py"; fi
  if [ -f "$SHARE/installed.txt" ] && [ -n "$cli" ]; then
    local uargs=(uninstall)
    [ "$PURGE" = 1 ] && uargs+=(--purge)
    [ "$DRY" = 1 ] && uargs+=(--dry-run)
    printf '    %s+ %s %s%s\n' "$_B" "$cli" "${uargs[*]}" "$_N"
    $cli "${uargs[@]}"
  else
    say "no refrakt install manifest ($SHARE/installed.txt); nothing for 'refrakt uninstall' to remove"
  fi
  if command -v systemctl >/dev/null 2>&1 && systemctl --user show-environment >/dev/null 2>&1; then
    run systemctl --user daemon-reload || true
  fi
  # installer-owned extras that refrakt uninstall does not track
  [ -d "$GS_PREFIX" ] && run rm -rf "$GS_PREFIX"
  [ -f "$VENV/.refrakt-installer" ] && run rm -rf "$VENV"
  # upstream shader packs fetched by `refrakt install` (refrakt shaders update) carry a
  # .refrakt-source.json; your own .fx files in the same tree are kept
  local srcjson
  while IFS= read -r srcjson; do
    run rm -rf "$(dirname "$srcjson")"
  done < <(find "$SHARE/shaders" -name .refrakt-source.json 2>/dev/null)
  [ -d "$SHARE/shaders" ] && [ "$DRY" = 0 ] && find "$SHARE/shaders" -depth -type d -empty -delete 2>/dev/null || true
  if [ "$PURGE" = 1 ]; then
    [ -d "$XDG_CONF/refrakt" ] && run rm -rf "$XDG_CONF/refrakt"   # refrakt.ini + your presets
    [ -d "$SHARE/models" ] && run rm -rf "$SHARE/models"
    [ -d "$XDG_CACHE/refrakt/gamescope-src" ] && run rm -rf "$XDG_CACHE/refrakt/gamescope-src"
    [ -d "$XDG_CACHE/refrakt/gamescope-build" ] && run rm -rf "$XDG_CACHE/refrakt/gamescope-build"
    [ -d "$XDG_CACHE/refrakt/trt" ] && run rm -rf "$XDG_CACHE/refrakt/trt"
    if [ "$FROM_CLONE" = 0 ] && [ "$SRC" = "$HOME/.local/src/refrakt" ] && [ -d "$SRC/.git" ]; then
      run rm -rf "$SRC"
    fi
  else
    [ -d "$SHARE/models" ] && say "kept depth models: $SHARE/models (--purge removes them)"
    [ "$FROM_CLONE" = 0 ] && [ -d "$SRC/.git" ] && say "kept source: $SRC (--purge removes it)"
  fi
  local dd
  for dd in "$LIBDIR/python" "$LIBDIR" "$SHARE" "$XDG_CACHE/refrakt" "$HOME/.local/src"; do
    [ -d "$dd" ] && [ "$DRY" = 0 ] && rmdir "$dd" 2>/dev/null || true
  done
  say "packages installed with pacman are kept (they may be used by other programs)"
  ok "refrakt removed"
}

main "$@"
