#!/bin/sh
# SPDX-License-Identifier: MIT-0
# Build refrakt-lw-helper.exe (Windows, runs under Wine) with clang-cl + lld-link.
#   XWIN=~/.cache/refrakt/xwin/sdk effects/framewarp/helper/build.sh [OUTDIR] [NGX_INCLUDE_DIR]
# MSVC ABI is required, not mingw: NVSDK_NGX_Parameter is a C++ interface with
# overloaded virtuals, and MSVC lays those out in a different vtable order than
# the Itanium ABI. XWIN: an xwin sysroot (MSVC CRT + Windows SDK; fetching it
# means accepting Microsoft's licence yourself; nothing from it is shipped).
# NGX_INCLUDE_DIR: the public NVIDIA DLSS SDK headers that `meson setup -Ddlss=enabled`
# fetches into <builddir>/effects/dlss/ngx_sdk_include (NVIDIA licence, never committed).
# Vulkan headers: the system ones (/usr/include/vulkan) through a private include dir.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../../../build/framewarp-helper}
ngx=${2:-$here/../../../build/effects/dlss/ngx_sdk_include}
XWIN=${XWIN:-$HOME/.cache/refrakt/xwin/sdk}
[ -f "$ngx/nvsdk_ngx_vk.h" ] || { echo "no NGX SDK headers in $ngx (meson setup -Ddlss=enabled first)"; exit 1; }
[ -d /usr/include/vulkan ] || { echo "no Vulkan headers in /usr/include/vulkan"; exit 1; }
[ -d "$XWIN/crt/include" ] || { echo "no xwin sysroot at $XWIN"; exit 1; }
mkdir -p "$out/inc"
ln -sfn /usr/include/vulkan "$out/inc/vulkan"
[ -d /usr/include/vk_video ] && ln -sfn /usr/include/vk_video "$out/inc/vk_video"
SYS="/imsvc $XWIN/crt/include /imsvc $XWIN/sdk/include/ucrt /imsvc $XWIN/sdk/include/um /imsvc $XWIN/sdk/include/shared"
LIBS="/libpath:$XWIN/crt/lib/x86_64 /libpath:$XWIN/sdk/lib/um/x86_64 /libpath:$XWIN/sdk/lib/ucrt/x86_64"
# shellcheck disable=SC2086
clang-cl --target=x86_64-pc-windows-msvc -fuse-ld=lld /nologo /std:c++20 /O2 /EHsc /MT /W3 \
  /D_CRT_SECURE_NO_WARNINGS -Wno-unused-command-line-argument -Wno-microsoft -Wno-unknown-pragmas $SYS \
  /imsvc "$out/inc" /imsvc "$ngx" \
  "$here/lw_helper.cpp" /Fo"$out/" /Fe"$out/refrakt-lw-helper.exe" \
  /link /NOLOGO $LIBS kernel32.lib user32.lib
echo "$out/refrakt-lw-helper.exe"
