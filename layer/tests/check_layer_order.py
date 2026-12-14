#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Loader check (no window): with tools/layer-test-env.sh the build-tree layer is
the one loaded (an installed refrakt.json must not shadow it) and it sits above
gamescope's WSI layer when that is installed (else HDR colour spaces are hidden).
Usage: check_layer_order.py SOURCE_ROOT BUILD_DIR. Exit 77 = skipped."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

src, build = sys.argv[1], sys.argv[2]
vi = shutil.which("vulkaninfo")
if not vi:
    print("vulkaninfo not found; skipped")
    sys.exit(77)
with tempfile.TemporaryDirectory(prefix="refrakt-order.") as work:
    env = {k: v for k, v in os.environ.items() if not k.startswith("REFRAKT")}
    env.update(ENABLE_GAMESCOPE_WSI="1", VK_LOADER_DEBUG="layer")
    r = subprocess.run([os.path.join(src, "tools", "layer-test-env.sh"), "-b", build, "-w", work,
                        "-m", "off", "--", vi, "--summary"],
                       capture_output=True, text=True, env=env, timeout=60)
out = r.stdout + r.stderr
m = re.search(r"vkCreateInstance layer callstack setup to:(.*?)<Drivers>", out, re.S)
if r.returncode != 0 or not m:
    print(out[-2000:])
    print("vulkaninfo failed or no callstack printed; skipped")
    sys.exit(77)
stack = re.findall(r"^\[Vulkan Loader\] LAYER:\s+(VK_LAYER_\w+)\s*$", m.group(1), re.M)
libs = re.findall(r"Library:\s+(\S+)", m.group(1))
print("layer stack (app -> driver):", " > ".join(stack))
fail = 0
if "VK_LAYER_REFRAKT_post" not in stack:
    print("FAIL: refrakt layer not loaded"); fail = 1
else:
    lib = libs[stack.index("VK_LAYER_REFRAKT_post")] if len(libs) == len(stack) else ""
    if os.path.realpath(build) not in os.path.realpath(lib):
        print(f"FAIL: refrakt loaded from {lib!r}, not the build tree"); fail = 1
    wsi = [i for i, n in enumerate(stack) if "gamescope_wsi" in n]
    if wsi and wsi[0] < stack.index("VK_LAYER_REFRAKT_post"):
        print("FAIL: refrakt is below gamescope's WSI layer"); fail = 1
sys.exit(fail)
