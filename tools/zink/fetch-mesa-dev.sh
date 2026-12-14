#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Fetches a Mesa development snapshot package (default: mesa-git from the configured pacman
# repos, e.g. CachyOS) and extracts its libraries into a private directory for Zink games
# only. Nothing is installed system-wide: the desktop keeps the system Mesa. refrakt never
# downloads Mesa on its own: `refrakt setup` (install.sh's "beta Mesa" question) runs this
# script only when you answer yes, and sets zink.mesa_dir. By hand:
#   refrakt config set zink.mesa_dir <printed dir>      (or REFRAKT_ZINK_MESA=<dir>)
# The launcher checks that Zink starts with it (renderer string) and falls back to the
# system Mesa otherwise (docs/zink.md "Performance").
# Usage: tools/zink/fetch-mesa-dev.sh [package]   (needs pacman, curl, bsdtar, pacman-key)
set -euo pipefail
pkg=${1:-mesa-git}
dest_root=${XDG_DATA_HOME:-$HOME/.local/share}/refrakt/mesa-dev
cache=${XDG_CACHE_HOME:-$HOME/.cache}/refrakt/mesa-dev
mkdir -p "$cache" "$dest_root"

url=$(pacman -Sp "$pkg" --nodeps 2>/dev/null | grep -E "/${pkg}-[^/]*\.pkg\.tar\.[a-z]+$" | tail -1 || true)
[ -n "$url" ] || { echo "package $pkg not found in the pacman repos" >&2; exit 1; }
file=$cache/${url##*/}
if [ ! -f "$file" ]; then
  curl -fsSL --retry 3 -o "$file.part" "$url"
  mv "$file.part" "$file"
fi
curl -fsL --retry 3 -o "$file.sig" "$url.sig"
pacman-key --verify "$file.sig" "$file" >/dev/null 2>&1 || { echo "signature check failed for $file" >&2; exit 1; }

ver=$(basename "$file" | sed -E "s/^${pkg}-//; s/\.pkg\.tar\.[a-z]+$//")
dest=$dest_root/$ver
rm -rf "$dest.tmp"
mkdir -p "$dest.tmp"
bsdtar -xf "$file" -C "$dest.tmp" usr/lib
lib=$dest/usr/lib
# Vulkan ICD manifests (RADV, ANV, ...) for AMD / Intel ([mesa] vulkan): copies pointing at the
# private driver libraries, in <lib>/vulkan-icd/. Packages without Vulkan drivers have none.
if bsdtar -xf "$file" -C "$dest.tmp" usr/share/vulkan/icd.d 2>/dev/null; then
  mkdir -p "$dest.tmp/usr/lib/vulkan-icd"
  for j in "$dest.tmp"/usr/share/vulkan/icd.d/*.json; do
    [ -e "$j" ] || continue
    sed -E "s#(\"library_path\"[[:space:]]*:[[:space:]]*\")([^\"]*/)?([^\"/]+\")#\\1$lib/\\3#" \
      "$j" > "$dest.tmp/usr/lib/vulkan-icd/${j##*/}"
  done
fi
rm -rf "$dest"
mv "$dest.tmp" "$dest"
for f in libGLX_mesa.so.0 libEGL_mesa.so.0 dri/zink_dri.so; do
  [ -e "$lib/$f" ] || { echo "$pkg has no $f" >&2; exit 1; }
done
echo "$lib"
