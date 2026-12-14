# SPDX-License-Identifier: MIT-0
"""Minimal, fast GLB/VRM reader for the studio: node transforms, POSITION / NORMAL / TEXCOORD_0, indices,
base-colour texture + factor, alphaMode / alphaCutoff, doubleSided. Much faster than a general scene loader,
which matters when models change every few frames. Falls back to trimesh for .gltf (external buffers) in
gl.load_gltf.

Posed models (`load_glb(path, pose=i)`): the converter writes one skinned mesh plus an animation whose i-th
key is pose i. The reader takes the i-th key of every channel, computes the joint matrices and skins
positions and normals on the CPU (linear blend skinning, JOINTS_0 / WEIGHTS_0, up to 4 influences), so the
renderer still gets a static mesh. Morph targets are ignored.
"""
import io
import json
import struct

import numpy as np

_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _read(path):
    b = open(path, "rb").read()
    magic, _, _ = struct.unpack_from("<4sII", b, 0)
    if magic != b"glTF":
        raise ValueError("not a GLB")
    off, js, bin_ = 12, None, b""
    while off < len(b):
        n, kind = struct.unpack_from("<II", b, off)
        chunk = b[off + 8: off + 8 + n]
        if kind == 0x4E4F534A:
            js = json.loads(chunk)
        elif kind == 0x004E4942:
            bin_ = chunk
        off += 8 + n
    return js, bin_


def _accessor(js, bin_, i):
    a = js["accessors"][i]
    bv = js["bufferViews"][a["bufferView"]]
    dt = np.dtype(_CT[a["componentType"]])
    nc = _NC[a["type"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride", 0)
    cnt = a["count"]
    if stride and stride != dt.itemsize * nc:
        raw = np.frombuffer(bin_, np.uint8, stride * (cnt - 1) + dt.itemsize * nc, start)
        out = np.lib.stride_tricks.as_strided(raw, (cnt, dt.itemsize * nc), (stride, 1)).copy()
        x = out.view(dt).reshape(cnt, nc)
    else:
        x = np.frombuffer(bin_, dt, cnt * nc, start).reshape(cnt, nc)
    if a.get("normalized"):
        x = x.astype(np.float32) / np.iinfo(dt).max
    return x


def _node_matrix(n, trs=None):
    if "matrix" in n and not trs:
        return np.array(n["matrix"], np.float64).reshape(4, 4).T
    trs = trs or {}
    t = np.array(trs.get("translation", n.get("translation", [0, 0, 0])), np.float64)
    q = np.array(trs.get("rotation", n.get("rotation", [0, 0, 0, 1])), np.float64)
    q = q / max(1e-12, float(np.linalg.norm(q)))
    s = np.array(trs.get("scale", n.get("scale", [1, 1, 1])), np.float64)
    x, y, z, w = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R * s
    M[:3, 3] = t
    return M


def _pose_trs(js, bin_, key):
    """Per-node TRS overrides from key `key` of every animation channel (first animation)."""
    anims = js.get("animations") or []
    if not anims:
        return {}
    an = anims[0]
    times = sorted({float(t) for s_ in an["samplers"] for t in _accessor(js, bin_, s_["input"])[:, 0]})
    if not times:
        return {}
    t_k = times[min(key, len(times) - 1)]
    out = {}
    for ch in an["channels"]:
        tgt = ch["target"]
        if "node" not in tgt or tgt["path"] not in ("translation", "rotation", "scale"):
            continue
        smp = an["samplers"][ch["sampler"]]
        ti = _accessor(js, bin_, smp["input"])[:, 0]
        vals = _accessor(js, bin_, smp["output"]).astype(np.float64)
        if smp.get("interpolation") == "CUBICSPLINE":
            vals = vals[1::3]
        k = int(np.argmin(np.abs(ti - t_k)))
        out.setdefault(tgt["node"], {})[tgt["path"]] = vals[k].tolist()
    return out


def _globals(js, trs):
    """World matrix of every node (scene roots down)."""
    nodes = js.get("nodes", [])
    G = [None] * len(nodes)
    kids = {c for n in nodes for c in n.get("children", [])}
    stack = [(i, np.eye(4)) for i in range(len(nodes)) if i not in kids]
    while stack:
        i, P = stack.pop()
        G[i] = P @ _node_matrix(nodes[i], trs.get(i))
        stack += [(c, G[i]) for c in nodes[i].get("children", [])]
    return G


def _skin(js, bin_, skin_i, G, at, p, n):
    sk = js["skins"][skin_i]
    joints = sk["joints"]
    ibm = (_accessor(js, bin_, sk["inverseBindMatrices"]).astype(np.float64).reshape(-1, 4, 4).transpose(0, 2, 1)
           if "inverseBindMatrices" in sk else np.tile(np.eye(4), (len(joints), 1, 1)))
    J = np.stack([G[j] for j in joints]) @ ibm  # (nj, 4, 4)
    ji = _accessor(js, bin_, at["JOINTS_0"]).astype(np.int64)
    wt = _accessor(js, bin_, at["WEIGHTS_0"]).astype(np.float64)
    wt = wt / np.maximum(wt.sum(1, keepdims=True), 1e-12)
    B = np.einsum("nk,nkij->nij", wt, J[ji][:, :, :3, :])  # (N, 3, 4) blended
    pw = np.einsum("nij,nj->ni", B[:, :, :3], p) + B[:, :, 3]
    nw = np.einsum("nij,nj->ni", B[:, :, :3], n)
    nw /= np.linalg.norm(nw, axis=1, keepdims=True).clip(1e-9)
    return pw, nw


def pose_sidecar(path):
    """The converter's sidecar (<stem>.json) of a posed GLB, or None."""
    import os
    sp = os.path.splitext(path)[0]
    if sp.endswith(".flat"):
        sp = sp[:-5]
    try:
        d = json.load(open(sp + ".json"))
    except (OSError, ValueError):
        return None
    return d if d.get("posed") else None


def load_glb(path, max_tex=1024, pose=None):
    """-> (parts [((verts (N, 8) float32 pos/nrm/uv, idx uint32), PIL image or None, factor, alphaMode, cutoff,
    double)],
    points (K, 3) float32) in the same layout as gl.load_gltf.
    With pose=i (posed models): skinned to pose i, re-centred (x/z bounding-box centre at 0, lowest point at
    y = 0), and a third value: the sidecar's pose meta with capsules / prop moved by the same offset."""
    from PIL import Image
    js, bin_ = _read(path)
    G = _globals(js, _pose_trs(js, bin_, pose)) if pose is not None else None
    images = {}

    def image(ti):
        if ti in images:
            return images[ti]
        tex = js["textures"][ti]
        src = tex.get("source")
        if src is None:  # KHR_texture_basisu / webp extensions: take the extension source if present
            for ext in tex.get("extensions", {}).values():
                src = ext.get("source", src)
        im = None
        if src is not None:
            imd = js["images"][src]
            if "bufferView" in imd:
                bv = js["bufferViews"][imd["bufferView"]]
                o = bv.get("byteOffset", 0)
                im = Image.open(io.BytesIO(bin_[o:o + bv["byteLength"]]))
                im.draft("RGBA", (max_tex, max_tex))  # JPEG: decode at reduced size
                im = im.convert("RGBA")
                if max(im.size) > max_tex:
                    sc = max_tex / max(im.size)
                    im = im.resize((max(1, int(im.size[0] * sc)), max(1, int(im.size[1] * sc))), Image.BILINEAR)
        images[ti] = im
        return im

    parts, pts = [], []
    scene = js.get("scenes", [{}])[js.get("scene", 0)] if js.get("scenes") else {"nodes": list(range(len(js.get("nodes", []))))}
    stack = [(i, np.eye(4)) for i in scene.get("nodes", [])]
    while stack:
        ni, parent = stack.pop()
        node = js["nodes"][ni]
        M = parent @ _node_matrix(node)
        stack += [(c, M) for c in node.get("children", [])]
        if "mesh" not in node:
            continue
        Nm = np.linalg.inv(M[:3, :3]).T
        for prim in js["meshes"][node["mesh"]]["primitives"]:
            if prim.get("mode", 4) != 4:
                continue
            at = prim["attributes"]
            p = _accessor(js, bin_, at["POSITION"]).astype(np.float64)
            n0 = (_accessor(js, bin_, at["NORMAL"]).astype(np.float64) if "NORMAL" in at
                  else np.tile([0.0, 1.0, 0.0], (len(p), 1)))
            skinned = pose is not None and "skin" in node and "JOINTS_0" in at and "WEIGHTS_0" in at
            if skinned:  # glTF: a skinned mesh ignores its node transform
                pw, n = _skin(js, bin_, node["skin"], G, at, p, n0)
            else:
                pw = p @ M[:3, :3].T + M[:3, 3]
                n = n0 @ Nm.T
                n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)
            uv = _accessor(js, bin_, at["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in at else np.zeros((len(p), 2))
            idx = (_accessor(js, bin_, prim["indices"]).reshape(-1).astype(np.int64) if "indices" in prim
                   else np.arange(len(p)))
            if not skinned and np.linalg.det(M[:3, :3]) < 0:  # mirrored node: keep counter-clockwise front faces
                idx = idx.reshape(-1, 3)[:, ::-1].reshape(-1)
            img, factor, mode, cut, double = None, (1, 1, 1, 1), "OPAQUE", 0.5, False
            if "material" in prim:
                m = js["materials"][prim["material"]]
                pbr = m.get("pbrMetallicRoughness", {})
                factor = tuple(pbr.get("baseColorFactor", [1, 1, 1, 1]))
                if "baseColorTexture" in pbr:
                    img = image(pbr["baseColorTexture"]["index"])
                mode = m.get("alphaMode", "OPAQUE").upper()
                cut = m.get("alphaCutoff", 0.5)
                double = bool(m.get("doubleSided", False))
            # glTF uv origin is top-left and textures are uploaded top row first: v is used as is
            data = (np.concatenate([pw, n, uv], 1).astype(np.float32), idx.astype(np.uint32))
            parts.append((data, img, factor, mode, cut, double))
            pts.append(pw[:: max(1, len(pw) // 3000)])
    if pose is not None:
        return _recentre(parts, pts, path, pose)
    pts = np.concatenate(pts, 0)
    if len(pts) > 6000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 6000, replace=False)]
    return parts, pts.astype(np.float32)


def _recentre(parts, pts, path, pose):
    lo = np.min([d[0][:, :3].min(0) for d, *_ in parts], 0)
    hi = np.max([d[0][:, :3].max(0) for d, *_ in parts], 0)
    off = np.array([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2], np.float32)
    for (verts, _), *_ in parts:
        verts[:, :3] += off
    pts = np.concatenate(pts, 0) + off
    if len(pts) > 6000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 6000, replace=False)]
    side = pose_sidecar(path) or {}
    poses = side.get("poses") or []
    info = dict(poses[pose]) if pose < len(poses) else {"kind": "rest"}
    info["index"] = pose
    info["rest_height"] = side.get("height")
    caps = np.array(info.get("capsules") or np.zeros((0, 7)), np.float64).reshape(-1, 7)
    caps[:, 0:3] += off
    caps[:, 3:6] += off
    info["capsules"] = caps
    if info.get("prop"):
        pr = dict(info["prop"])
        pr["center"] = (np.array(pr["center"]) + off).tolist()
        info["prop"] = pr
    return parts, pts.astype(np.float32), info
