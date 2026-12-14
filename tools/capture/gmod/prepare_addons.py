# SPDX-License-Identifier: MIT-0
"""Extract downloaded workshop items into a scratch GMod addons dir and index their content.

    python3 -I prepare_addons.py [--delete-src] ADDONS_DIR OUT_INDEX.json CONTENT_DIR [CONTENT_DIR ...]

CONTENT_DIR = <steamcmd install>/steamapps/workshop/content/4000. Each item <id> becomes the folder
addon ADDONS_DIR/ws_<id>/ (skipped when already extracted). The index lists per item: title (from the
GMA header), playermodels (player_manager.AddValidModel calls whose .mdl exists in the item) and maps
(maps/*.bsp).
"""
import glob
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gma  # noqa: E402

ADDVALID = re.compile(r'AddValidModel\s*\(\s*["\']([^"\']+)["\']\s*,\s*["\']([^"\']+\.mdl)["\']', re.I)


def scan(item_dir):
    models, maps = [], []
    for lua in glob.glob(os.path.join(item_dir, "lua", "**", "*.lua"), recursive=True):
        try:
            src = open(lua, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        for name, mdl in ADDVALID.findall(src):
            mdl = mdl.replace("\\", "/").lower()
            if os.path.isfile(os.path.join(item_dir, mdl)):
                models.append({"name": name, "mdl": mdl})
    for b in glob.glob(os.path.join(item_dir, "maps", "*.bsp")):
        maps.append(os.path.basename(b)[:-4])
    seen, uniq = set(), []
    for m in models:
        if m["mdl"] not in seen:
            seen.add(m["mdl"])
            uniq.append(m)
    return uniq, sorted(maps)


DELETE_SRC = False


def main():
    global DELETE_SRC
    args = sys.argv[1:]
    if "--delete-src" in args:
        args.remove("--delete-src")
        DELETE_SRC = True
    addons, out, contents = args[0], args[1], args[2:]
    index = json.load(open(out)) if os.path.isfile(out) else {}
    for cdir in contents:
        for item in sorted(os.listdir(cdir)):
            src = os.path.join(cdir, item)
            files = [f for f in glob.glob(os.path.join(src, "*")) if f.endswith((".gma", ".bin"))]
            if not files:
                continue
            dst = os.path.join(addons, "ws_" + item)
            done = os.path.join(dst, ".refrakt_done")
            if not os.path.isfile(done) or item not in index:
                title = "?"
                try:
                    for f in files:
                        info, n = gma.extract(f, dst)
                        title = info["name"]
                except Exception as e:  # broken / unknown archive: skip the item
                    print(f"{item}: {e}")
                    continue
                open(done, "w").write(title + "\n")
                models, maps = scan(dst)
                if maps and not models:  # map packs: their Lua (map scripts, SandEv...) would run on every map
                    shutil.rmtree(os.path.join(dst, "lua"), ignore_errors=True)
                    shutil.rmtree(os.path.join(dst, "gamemodes"), ignore_errors=True)
                index[item] = {"title": title, "models": models, "maps": maps}
                print(f"{item}: {title}: {len(models)} playermodels, maps {maps}")
            if DELETE_SRC and os.path.isfile(done):  # disk cap: keep only the extracted copy
                for f in files:
                    os.remove(f)
                open(os.path.join(src, ".extracted"), "w").write("ws_" + item + "\n")  # keeps ws_download.sh from refetching
    json.dump(index, open(out, "w"), indent=1)
    print("items", len(index), "playermodels", sum(len(v["models"]) for v in index.values()),
          "maps", sum(len(v["maps"]) for v in index.values()))


if __name__ == "__main__":
    main()
