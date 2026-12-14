#!/bin/sh
# SPDX-License-Identifier: MIT-0
# Builds VK_LAYER_REFRAKT_objcount (vk_objcount.cpp) + its manifest into OUT_DIR.
# Use: VK_LAYER_PATH=OUT_DIR VK_INSTANCE_LAYERS=VK_LAYER_REFRAKT_objcount REFRAKT_OBJCOUNT_FILE=/path/oc-%p.csv
set -e
# -z nodelete: the CSV writer is a detached thread; the loader dlcloses layers at vkDestroyInstance
OUT=${1:?usage: build_objcount.sh OUT_DIR}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
c++ -std=c++20 -O2 -fPIC -shared -fvisibility=hidden -Wl,-z,nodelete -o "$OUT/libVkLayer_refrakt_objcount.so" "$HERE/vk_objcount.cpp" -lpthread
cat >"$OUT/VkLayer_refrakt_objcount.json" <<JSON
{
  "file_format_version": "1.2.0",
  "layer": {
    "name": "VK_LAYER_REFRAKT_objcount",
    "type": "GLOBAL",
    "library_path": "$OUT/libVkLayer_refrakt_objcount.so",
    "api_version": "1.3.0",
    "implementation_version": "1",
    "description": "refrakt leak soak: live Vulkan object counts"
  }
}
JSON
echo "built $OUT/libVkLayer_refrakt_objcount.so"
