# SPDX-License-Identifier: MIT-0
"""refrakt-fx-check --params: the JSON slider list refrakt-panel reads for
ReShade .fx effects (ui_min / ui_max / ui_type / ui_label annotations).
Usage: test_fx_params.py <refrakt-fx-check> <shader dir>"""
import json
import os
import subprocess
import sys
import tempfile

chk, shaders = sys.argv[1], sys.argv[2]
with tempfile.TemporaryDirectory() as home:
    env = dict(os.environ, HOME=home, XDG_DATA_HOME=os.path.join(home, "data"),
               REFRAKT_FX_BUNDLED_DIR=os.path.join(home, "none"))
    out = subprocess.run([chk, shaders, "--params", "fx:Tint.fx:Tint"], env=env,
                         capture_output=True, text=True, check=True).stdout
    ps = {p["name"]: p for p in json.loads(out)}
    assert set(ps) == {"Strength", "TintColor.x", "TintColor.y", "TintColor.z", "Mode", "Invert"}, ps
    s = ps["Strength"]
    assert (s["type"], s["min"], s["max"], s["default"], s["label"]) == ("Float", 0, 2, 0.5, "Strength"), s
    assert ps["TintColor.y"]["type"] == "Color" and ps["TintColor.y"]["default"] == 0.5
    assert (ps["Mode"]["type"], ps["Mode"]["max"], ps["Mode"]["default"]) == ("Int", 2, 1)  # 3 ui_items
    assert ps["Invert"]["type"] == "Bool"
    r = subprocess.run([chk, shaders, "--params", "fx:Missing.fx:X"], env=env, capture_output=True)
    assert r.returncode == 1, r
print("ok")
