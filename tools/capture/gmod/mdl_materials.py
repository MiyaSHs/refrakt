# SPDX-License-Identifier: MIT-0
"""Offline material survey of GMod models: which models use see-through materials ($translucent, $alpha < 1;
$additive glows excluded) that Source draws without depth writes.

Reads the .mdl texture table + cdmaterials dirs and the item's .vmt files (from the extracted addon store).

    python3 mdl_materials.py MODELS.json OUT.jsonl [--store ~/.cache/refrakt/gmod-addons]
MODELS.json: [{"mdl": ..., "item": ...}, ...]
"""
import argparse
import json
import os
import re
import struct

PARAM = re.compile(r'"?\$([a-z0-9_]+)"?\s+"?([^"\s{}]+)"?')


def mdl_materials(path):
    """-> list of material paths (without extension) the model may use, lowercase, '/' separated."""
    b = open(path, "rb").read()
    if b[:4] != b"IDST":
        return []
    ntex, itex, ncd, icd = struct.unpack_from("<4i", b, 204)

    def cstr(o):
        e = b.find(b"\0", o)
        return b[o:e].decode("latin-1")

    names = []
    for i in range(min(ntex, 512)):
        base = itex + 64 * i
        (nameoff,) = struct.unpack_from("<i", b, base)
        names.append(cstr(base + nameoff))
    dirs = []
    for i in range(min(ncd, 64)):
        (o,) = struct.unpack_from("<i", b, icd + 4 * i)
        dirs.append(cstr(o))
    out = []
    for n in names:
        for d in dirs or [""]:
            out.append((d + n).replace("\\", "/").lower().strip("/"))
    return names, dirs, out


def find_vmt(roots, rel):
    for r in roots:
        p = os.path.join(r, "materials", rel + ".vmt")
        if os.path.exists(p):
            return p
    return None


def vmt_params(path, roots, depth=0):
    try:
        t = open(path, encoding="latin-1").read().lower()
    except OSError:
        return None, {}
    t = re.sub(r"//[^\n]*", "", t)
    m = re.match(r'\s*"?([a-z0-9_]+)"?', t)
    shader = m.group(1) if m else ""
    params = {k: v for k, v in PARAM.findall(t)}
    if shader == "patch" and depth < 3:
        inc = re.search(r'"?include"?\s+"([^"]+)"', t)
        if inc:
            ip = inc.group(1).replace("\\", "/")
            ip = ip[len("materials/"):] if ip.startswith("materials/") else ip
            ip = ip[:-4] if ip.endswith(".vmt") else ip
            p2 = find_vmt(roots, ip)
            if p2:
                shader, base = vmt_params(p2, roots, depth + 1)
                base.update(params)
                params = base
    return shader, params


def classify(mdl_path, roots):
    try:
        names, dirs, cands = mdl_materials(mdl_path)
    except (OSError, struct.error, ValueError):
        return None
    mats = []
    for n in names:
        p = None
        for d in dirs or [""]:
            p = find_vmt(roots, (d + n).replace("\\", "/").lower().strip("/"))
            if p:
                break
        if not p:
            mats.append({"name": n, "found": False})
            continue
        shader, pr = vmt_params(p, roots)

        def f(k, dflt=0.0):
            try:
                return float(pr.get(k, dflt))
            except ValueError:
                return dflt
        tr, add, at = f("translucent") > 0, f("additive") > 0, f("alphatest") > 0
        alpha = f("alpha", 1.0)
        mats.append({"name": n, "found": True, "shader": shader, "tr": tr, "add": add, "at": at,
                     "alpha": alpha, "nodepth": (not add) and (tr or alpha < 0.99)})
    return mats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models")
    ap.add_argument("out")
    ap.add_argument("--store", default=os.path.expanduser("~/.cache/refrakt/gmod-addons"))
    a = ap.parse_args()
    n = nd = 0
    with open(a.out, "w") as fo:
        for m in json.load(open(a.models)):
            root = os.path.join(a.store, "ws_" + str(m["item"]))
            mats = classify(os.path.join(root, m["mdl"]), [root])
            rec = {"mdl": m["mdl"], "item": m["item"], "mats": mats, "offline": True}
            fo.write(json.dumps(rec) + "\n")
            n += 1
            nd += bool(mats and any(x.get("nodepth") for x in mats))
    print(f"{n} models, {nd} with see-through (non-additive) materials")


if __name__ == "__main__":
    main()
