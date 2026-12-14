#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Build-time guard: fails if the injection blocklist or its enforcement points
were removed or weakened.

usage: check_enforcement.py <source root> <refrakt-blockcheck> [libVkLayer_refrakt.so]
"""
import re
import subprocess
import sys
from pathlib import Path

errors = []


def need(cond, msg):
    if not cond:
        errors.append(msg)


def function_body(src: str, name: str) -> str:
    m = re.search(r"VKAPI_CALL\s+" + name + r"\s*\(", src)
    if not m:
        return ""
    i = src.find("{", m.end())
    depth = 0
    for j in range(i, len(src)):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                return src[i:j]
    return ""


root = Path(sys.argv[1])
helper = sys.argv[2]
lib = Path(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else None

# 1. enforcement points in the layer
layer = (root / "layer/src/layer.cpp").read_text()
need('#include "blockguard.h"' in layer, "layer.cpp does not include blockguard.h")
for fn, call in (("CreateInstance", "blockguard::atInstance()"),
                 ("CreateDevice", "blockguard::atDevice()"),
                 ("CreateSwapchainKHR", "blockguard::atSwapchain()"),
                 ("QueuePresentKHR", "blockguard::atPresent()")):
    need(call in function_body(layer, fn), f"{fn} lost its {call} check")
guard = (root / "layer/src/blockguard.cpp").read_text()
need("isCompositorProcess" in guard and "evaluate(" in guard and "integrityOk" in guard,
     "blockguard.cpp no longer evaluates the blocklist")
need("getenv" not in guard, "blockguard.cpp must not read environment overrides")

# 2. no override knobs anywhere in the blocklist sources
for f in (root / "layer/blocklist").glob("*.cpp"):
    t = f.read_text()
    need(not re.search(r"getenv\s*\(", t), f"{f.name}: getenv() not allowed (no overrides)")
    need("--force" not in t and "--allow" not in t, f"{f.name}: override option not allowed")

# 3. list contents (via the helper, which also verifies the checksum)
def check(cmd, env=None):
    r = subprocess.run([helper, "--", *cmd], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", **(env or {})})
    return r.returncode, r.stdout


rc, out = check(["flatpak", "run", "org.vinegarhq.Sober"])
need(rc == 10 and "BLOCKED" in out, f"Sober not blocked: {rc} {out!r}")
rc, out = check(["wine", "Z:\\x\\RobloxPlayerBeta.exe"])
need(rc == 10, f"Roblox not blocked: {rc} {out!r}")
rc, out = check(["steam", "-applaunch", "252490"])
need(rc == 10, f"Rust AppID not blocked: {rc} {out!r}")
rc, out = check(["true"], {"PROTON_EAC_RUNTIME": "/r"})
need(rc == 10, f"PROTON_EAC_RUNTIME not blocked: {rc} {out!r}")
rc, out = check(["true"])
need(rc == 0 and "ALLOWED" in out, f"plain command not allowed: {rc} {out!r}")
r = subprocess.run([helper, "--checksum"], capture_output=True, text=True)
need(r.returncode == 0, "checksum self-check failed")

# 4. the shipped layer really contains the list and the guard
if lib and lib.exists():
    data = lib.read_bytes()
    for s in (b"org.vinegarhq.Sober", b"robloxplayerbeta", b"easyanticheat", b"PROTON_EAC_RUNTIME"):
        need(s in data, f"{lib.name} does not contain {s!r}")

if errors:
    print("blocklist enforcement check FAILED:\n  " + "\n  ".join(errors))
    sys.exit(1)
print("blocklist enforcement ok")
