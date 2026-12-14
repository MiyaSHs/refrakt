# SPDX-License-Identifier: MIT-0
"""CC0 clutter props for the map scenes (synth/scene_maps.py), downloaded at runtime, never committed.

    $SPY -m refrakt_ml.synth.props fetch [--n 120]     # -> ~/.cache/refrakt/synth-assets/props

Source: Poly Haven models (CC0; https://polyhaven.com/license), 1k glTF. Only the base-colour texture is fetched:
the .gltf is rewritten so it references nothing else (the studio draws base colour only). Real-world scale (m).
Kept: furniture, containers, props, industrial, seating, tables, plants, rocks, decorative, tools; polycount
<= 80k; largest side 0.25-3.5 m. `list_props()` -> entries {id, path, size (x, y, z m), tris, categories}.
"""
import argparse
import json
import os
import random
import time

from .assets import ASSETS, _get

PROPS = os.path.join(ASSETS, "props")
KEEP_CATS = {"furniture", "containers", "props", "industrial", "seating", "table", "plants", "rocks", "decorative",
             "tools", "electronics", "appliances", "shelves", "office", "vases", "potted plants", "lighting"}


def _strip_gltf(js, keep_uri):
    """Keep only baseColorTexture images; drop normal / ORM / emissive references."""
    used_tex = set()
    for m in js.get("materials", []):
        for k in ("normalTexture", "occlusionTexture", "emissiveTexture"):
            m.pop(k, None)
        pbr = m.setdefault("pbrMetallicRoughness", {})
        pbr.pop("metallicRoughnessTexture", None)
        if "baseColorTexture" in pbr:
            used_tex.add(pbr["baseColorTexture"]["index"])
        m.pop("extensions", None)
    texs = js.get("textures", [])
    imgs = js.get("images", [])
    new_img, img_map = [], {}
    new_tex, tex_map = [], {}
    for ti in sorted(used_tex):
        src = texs[ti]["source"]
        if not keep_uri(imgs[src].get("uri", "")):
            continue
        if src not in img_map:
            img_map[src] = len(new_img)
            new_img.append(imgs[src])
        tex_map[ti] = len(new_tex)
        t = dict(texs[ti])
        t["source"] = img_map[src]
        new_tex.append(t)
    for m in js.get("materials", []):
        pbr = m["pbrMetallicRoughness"]
        if "baseColorTexture" in pbr:
            if pbr["baseColorTexture"]["index"] in tex_map:
                pbr["baseColorTexture"]["index"] = tex_map[pbr["baseColorTexture"]["index"]]
            else:
                pbr.pop("baseColorTexture")
    js["textures"], js["images"] = new_tex, new_img
    if not new_tex:
        js.pop("textures")
        js.pop("images")
        js.pop("samplers", None)
    js.pop("extensionsUsed", None)
    js.pop("extensionsRequired", None)
    return js


def fetch(n=120, res="1k", seed=0):
    os.makedirs(PROPS, exist_ok=True)
    man_p = os.path.join(PROPS, "manifest.json")
    man = json.load(open(man_p)) if os.path.exists(man_p) else {"licence": "CC0 (Poly Haven)", "props": {}}
    lst = json.loads(_get("https://api.polyhaven.com/assets?t=models"))
    ids = []
    for aid, a in lst.items():
        cats = set(a.get("categories", []))
        dims = [x / 1000.0 for x in a.get("dimensions", [0, 0, 0])]  # mm -> m
        if not cats & KEEP_CATS or a.get("polycount", 1e9) > 80000 or "rigged" in cats:
            continue
        if not 0.25 <= max(dims or [0]) <= 3.5:
            continue
        ids.append(aid)
    ids.sort()
    random.Random(seed).shuffle(ids)
    for aid in ids:
        if len(man["props"]) >= n:
            break
        if aid in man["props"]:
            continue
        try:
            files = json.loads(_get(f"https://api.polyhaven.com/files/{aid}"))
            g = files["gltf"][res]["gltf"]
            d = os.path.join(PROPS, aid)
            os.makedirs(os.path.join(d, "textures"), exist_ok=True)
            js = json.loads(_get(g["url"]))

            def keep(uri):
                return "_diff_" in uri or "_diffuse" in uri.lower() or "_col" in uri.lower()
            js = _strip_gltf(js, keep)
            need = {b["uri"] for b in js.get("buffers", []) if "uri" in b} | \
                   {i["uri"] for i in js.get("images", []) if "uri" in i}
            for rel, inc in g["include"].items():
                if rel in need:
                    p = os.path.join(d, rel)
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    open(p, "wb").write(_get(inc["url"], 180))
            path = os.path.join(d, aid + ".gltf")
            json.dump(js, open(path, "w"))
            a = lst[aid]
            man["props"][aid] = {"path": path, "name": a.get("name"), "categories": a.get("categories"),
                                 "tris": a.get("polycount"), "size_m": [x / 1000.0 for x in a.get("dimensions", [])],
                                 "url": f"https://polyhaven.com/a/{aid}", "licence": "CC0"}
            json.dump(man, open(man_p, "w"), indent=0)
            print("prop", aid, flush=True)
            time.sleep(0.2)
        except Exception as e:  # noqa: BLE001
            print("polyhaven prop skip", aid, repr(e), flush=True)
    return man


def list_props():
    man_p = os.path.join(PROPS, "manifest.json")
    if not os.path.exists(man_p):
        return []
    out = []
    for aid, v in json.load(open(man_p))["props"].items():
        if os.path.exists(v["path"]):
            out.append({"id": aid, **v})
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--n", type=int, default=120)
    a = ap.parse_args()
    if a.cmd == "fetch":
        man = fetch(a.n)
        print(len(man["props"]), "props in", PROPS)


if __name__ == "__main__":
    main()
