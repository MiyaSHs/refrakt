#!/bin/sh
# SPDX-License-Identifier: MIT-0
# Build refrakt-ngx-helper.exe (Windows, runs under Wine) with clang-cl + lld-link.
#   XWIN=~/.cache/refrakt/xwin/sdk effects/ngxhelper/helper/build.sh [OUTDIR] [NGX_INCLUDE_DIR]
# Same toolchain and rules as effects/framewarp/helper/build.sh (MSVC ABI is
# required: NVSDK_NGX_Parameter's overloaded virtuals). The program contains
# the Frame Warp helper (lw_helper.cpp) plus DLSSNR; a copy named
# refrakt-lw-helper.exe is written next to it so lw_protocol users keep working.
# NGX_INCLUDE_DIR: the public NVIDIA DLSS SDK headers that `meson setup -Ddlss=enabled`
# fetches into <builddir>/effects/dlss/ngx_sdk_include (NVIDIA licence, never committed).
# XWIN: an xwin sysroot (MSVC CRT + Windows SDK; fetching it means accepting
# Microsoft's licence yourself; nothing from it is shipped).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../../../build/ngx-helper}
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
  /D_CRT_SECURE_NO_WARNINGS -Wno-unused-command-line-argument -Wno-microsoft -Wno-unknown-pragmas \
  -Wno-format-security $SYS /imsvc "$out/inc" /imsvc "$ngx" \
  "$here/ngx_helper.cpp" /Fo"$out/" /Fe"$out/refrakt-ngx-helper.exe" \
  /link /NOLOGO $LIBS kernel32.lib user32.lib
cp -f "$out/refrakt-ngx-helper.exe" "$out/refrakt-lw-helper.exe"
echo "$out/refrakt-ngx-helper.exe"
