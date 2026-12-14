#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Refreshes effects/third_party/ (the permissively licensed ReShade shaders
# bundled with refrakt) from upstream git clones. Only files whose own header
# carries a permissive licence, or that are the repository owner's own work in
# an MIT repository, are listed; see THIRD_PARTY.md. GPL / unlicensed files
# (e.g. SweetFX CRT.fx, FXAA.fxh, DPX.fx; Ganossa's AmbientLight.fx /
# FakeMotionBlur.fx, whose licence needs the author's permission to copy) are
# deliberately left out.
#
# usage: tools/fx-bundle-update.sh [CLONE_DIR]   (default ~/.cache/refrakt/fx-repos)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC=${1:-$HOME/.cache/refrakt/fx-repos}
DST=$ROOT/effects/third_party

clone() {  # name url branch
  if [ -d "$SRC/$1/.git" ]; then git -C "$SRC/$1" pull -q --ff-only
  else git clone -q --depth 1 -b "$3" "$2" "$SRC/$1"; fi
}
clone reshade-shaders-slim https://github.com/crosire/reshade-shaders slim
clone reshade-shaders-legacy https://github.com/crosire/reshade-shaders legacy
clone sweetfx-full https://github.com/CeeJayDK/SweetFX master
clone prod80-full https://github.com/prod80/prod80-ReShade-Repository master

copy() {  # src-repo dst-repo relpath...
  local s=$1 d=$2; shift 2
  for f in "$@"; do
    mkdir -p "$(dirname "$DST/$d/$f")"
    cp "$SRC/$s/$f" "$DST/$d/$f"
  done
}

rm -rf "$DST/reshade-core" "$DST/reshade-legacy" "$DST/sweetfx" "$DST/prod80"
copy reshade-shaders-slim reshade-core Shaders/ReShade.fxh Shaders/Deband.fx Shaders/UIMask.fx
copy reshade-shaders-legacy reshade-legacy Shaders/AdaptiveSharpen.fx Shaders/Colourfulness.fx \
  Shaders/MagicBloom.fx
sfx=()
for n in ASCII Cartoon CAS ChromaticAberration ColorMatrix Compare Curves FakeHDR FilmGrain Layer Levels \
         LumaSharpen Monochrome Nostalgia SMAA Splitscreen Technicolor2 Tonemap Vibrance Vignette; do
  sfx+=("Shaders/SweetFX/$n.fx")
done
copy sweetfx-full sweetfx LICENSE Shaders/SweetFX/SMAA.fxh Textures/SweetFX/AreaTex.png \
  Textures/SweetFX/SearchTex.png Textures/SweetFX/Layer.png "${sfx[@]}"
pd=$(cd "$SRC/prod80-full" && ls Shaders/*.fx Shaders/PD80_00_*.fxh | grep -v -e Bonus_LUT_pack -e Cinetools_LUT)
# shellcheck disable=SC2086
copy prod80-full prod80 LICENSE $pd Textures/pd80_bluenoise.png Textures/pd80_bluenoise_rgba.png \
  Textures/pd80_gaussnoise.png Textures/pd80_permtexture.png
for r in reshade-shaders-slim reshade-shaders-legacy sweetfx-full prod80-full; do
  echo "$r $(git -C "$SRC/$r" rev-parse --short HEAD)"
done
