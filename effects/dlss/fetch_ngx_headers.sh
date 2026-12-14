#!/bin/sh
# SPDX-License-Identifier: MIT-0
# Fetch the public NVIDIA DLSS/NGX SDK headers into a build directory.
# They are NOT MIT-0 (NVIDIA RTX SDKs licence) and must never be committed;
# meson calls this only with -Ddlss=enabled. Usage: fetch_ngx_headers.sh <outdir> <ref>
set -eu
out="$1"
ref="${2:-main}"
base="https://raw.githubusercontent.com/NVIDIA/DLSS/${ref}/include"
mkdir -p "$out"
for f in nvsdk_ngx.h nvsdk_ngx_defs.h nvsdk_ngx_defs_dlssd.h nvsdk_ngx_defs_vk.h \
         nvsdk_ngx_helpers.h nvsdk_ngx_helpers_vk.h nvsdk_ngx_helpers_dlssd.h \
         nvsdk_ngx_helpers_dlssd_vk.h nvsdk_ngx_params.h nvsdk_ngx_params_dlssd.h \
         nvsdk_ngx_vk.h; do
  if [ ! -s "$out/$f" ]; then
    curl -sSfL --retry 2 -o "$out/$f.tmp" "$base/$f"
    mv "$out/$f.tmp" "$out/$f"
  fi
done
echo "$out"
