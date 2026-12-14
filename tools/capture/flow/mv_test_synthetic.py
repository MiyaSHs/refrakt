# SPDX-License-Identifier: MIT-0
"""Self-test of mv_ingest.py on a synthetic recorder session (no game needed).

    ~/.cache/refrakt/ml-venv/bin/python tools/capture/flow/mv_test_synthetic.py

A noise texture pans by (dx, dy) colour pixels per frame; the MV buffer is written at half
resolution in a chosen convention (UE-style NDC velocity cur - prev, y up, as R16G16_SFLOAT and as
UE-encoded R16G16_UNORM; or pixel offsets cur -> prev). mv_ingest must find the convention,
beat zero motion, and write flow == (-dx, -dy) (current -> previous).
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mv_ingest as mi  # noqa: E402

W, H, RW, RH = 320, 180, 160, 90
DX, DY = 4.0, 2.0  # content moves right / down per frame


def make_session(root, mode):
    os.makedirs(root)
    rng = np.random.default_rng(1)
    big = rng.random((H // 4 + 40, W // 4 + 60, 3))
    big = np.kron(big, np.ones((4, 4, 1)))  # blocky texture, robust to bilinear warps
    with open(os.path.join(root, "session.json"), "w") as f:
        json.dump({"name": "synth"}, f)
    lines = []
    for i in range(6):
        ox, oy = int(100 - DX * i), int(60 - DY * i)  # moving the window left/up = content right/down
        img = big[oy:oy + H, ox:ox + W]
        bgra = np.concatenate([img[..., ::-1], np.ones((H, W, 1))], -1)
        (bgra * 255 + 0.5).astype(np.uint8).tofile(os.path.join(root, f"f{i:06d}.color.raw"))
        np.full((H, W), 0.5, np.float32).tofile(os.path.join(root, f"f{i:06d}.depth.raw"))
        if mode == "ue_float":  # NDC velocity cur - prev, y up
            v = np.array([DX / W * 2, -DY / H * 2], np.float32)
            mv = np.broadcast_to(v, (RH, RW, 2)).astype(np.float16)
            fmt = 83
        elif mode == "ue_unorm":
            v = np.array([DX / W * 2, -DY / H * 2], np.float32) * mi.UE_K + mi.UE_C
            mv = np.broadcast_to(np.round(v * 65535), (RH, RW, 2)).astype(np.uint16)
            fmt = 77
        else:  # render pixels, current -> previous
            v = np.array([-DX * RW / W, -DY * RH / H], np.float32)
            mv = np.broadcast_to(v, (RH, RW, 2)).astype(np.float16)
            fmt = 83
        mv.tofile(os.path.join(root, f"f{i:06d}.mv0.raw"))
        lines.append({"frame": i, "t": i / 60, "present": 100 + i, "clip": 1, "dropped": 0, "colorspace": 0,
                      "color": {"file": f"f{i:06d}.color.raw", "w": W, "h": H, "format": 44},
                      "depth": {"file": f"f{i:06d}.depth.raw", "w": W, "h": H, "format": 126, "render_w": W,
                                "render_h": H},
                      "layer_reversed_z": True,
                      "mv": [{"index": 0, "file": f"f{i:06d}.mv0.raw", "w": RW, "h": RH, "format": fmt,
                              "score": 9, "id": 7, "copies": 1, "reasons": "synthetic"}]})
    with open(os.path.join(root, "frames.jsonl"), "w") as f:
        for l in lines:
            f.write(json.dumps(l) + "\n")


def main():
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("ue_float", "ue_unorm", "px"):
            sess = os.path.join(tmp, mode)
            out = os.path.join(tmp, "out-" + mode)
            make_session(sess, mode)
            mi.main([sess, "--out", out, "--game", "synth", "--probe-down", "1"])
            meta = [json.loads(l) for l in open(os.path.join(out, "meta.jsonl"))]
            flow = np.load(os.path.join(out, meta[0]["id"] + "_flow.npy")).astype(np.float32)
            med = np.median(flow.reshape(-1, 2), 0)
            good = len(meta) == 5 and np.allclose(med, [-DX, -DY], atol=0.05) and meta[0]["lag"] == 0
            print(f"{mode}: {len(meta)} pairs, convention {meta[0]['convention']}, flow {med}, "
                  f"err {meta[0]['photometric_err']} vs zero {meta[0]['photometric_err_zero']} -> {'OK' if good else 'FAIL'}")
            ok &= bool(good)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
