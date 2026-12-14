# SPDX-License-Identifier: MIT-0
"""TensorRT latency of depth students (fp16, optional INT8 PTQ calibrated on game frames).

    python -m refrakt_ml.trt_bench --arch da2s --res 518x294,392x224 [--ckpt student.pt] [--int8 --calib DIR]
    python -m refrakt_ml.trt_bench --onnx model.onnx [--int8 --calib DIR]

Exports the model to ONNX at each resolution (static shape, as refraktd runs it), builds a TensorRT engine
(fp16; with --int8 also INT8 via the entropy calibrator on --calib frames) and times enqueueV3 with CUDA
events on a dedicated stream: warm-up, then --iters runs; prints min / p50 / p99 ms. Engines are written next
to the ONNX (--out-dir) so INT8 accuracy can be checked with evaluate --trt-engine.
Needs the `tensorrt` Python package (tensorrt-cu13, same version as refraktd's libnvinfer).
"""
import argparse
import glob
import json
import os
import random
import sys

import numpy as np
import torch

from .data import normalize

LOG = None


def trt():
    import tensorrt
    global LOG
    if LOG is None:
        LOG = tensorrt.Logger(tensorrt.Logger.WARNING)
    return tensorrt


def export(model, path, h, w, opset=17):
    model = model.eval().float().cpu()
    x = torch.randn(1, 3, h, w)
    with torch.no_grad():
        torch.onnx.export(model, (x,), path, input_names=["pixel_values"], output_names=["predicted_depth"],
                          opset_version=opset, dynamo=False)


def calib_batches(calib_dir, h, w, n=256, seed=0):
    """Game frames (any dataset dir with *.png) -> list of normalised (1,3,h,w) float32 numpy arrays."""
    from PIL import Image
    files = sorted(p for d in calib_dir.split(",") for p in glob.glob(os.path.join(d, "*.png"))
                   if not p.endswith(("_valid.png", "_tweight.png", "_tsrc.png", "hud.png")))
    random.Random(seed).shuffle(files)
    out = []
    for p in files[:n]:
        im = np.asarray(Image.open(p).convert("RGB").resize((w, h), Image.BILINEAR), np.float32) / 255
        x = normalize(torch.from_numpy(im).permute(2, 0, 1))[None]
        out.append(np.ascontiguousarray(x.numpy()))
    return out


def make_calibrator(batches, cache):
    T = trt()

    class Calib(T.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self.i = 0
            self.buf = torch.empty(batches[0].shape, device="cuda")

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self.i >= len(batches):
                return None
            self.buf.copy_(torch.from_numpy(batches[self.i]))
            self.i += 1
            return [int(self.buf.data_ptr())]

        def read_calibration_cache(self):
            return open(cache, "rb").read() if os.path.exists(cache) else None

        def write_calibration_cache(self, data):
            open(cache, "wb").write(bytes(data))
    return Calib()


def build(onnx_path, engine_path, fp16=True, int8=False, calib=None):
    T = trt()
    b = T.Builder(LOG)
    net = b.create_network(0)
    p = T.OnnxParser(net, LOG)
    if not p.parse(open(onnx_path, "rb").read()):
        raise SystemExit("\n".join(str(p.get_error(i)) for i in range(p.num_errors)))
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(T.MemoryPoolType.WORKSPACE, 2 << 30)
    if fp16:
        cfg.set_flag(T.BuilderFlag.FP16)
    if int8:
        cfg.set_flag(T.BuilderFlag.INT8)
        cfg.int8_calibrator = calib
    ser = b.build_serialized_network(net, cfg)
    if ser is None:
        raise SystemExit(f"engine build failed: {onnx_path}")
    open(engine_path, "wb").write(bytes(ser))
    return engine_path


class Runner:
    def __init__(self, engine_path):
        T = trt()
        self.rt = T.Runtime(LOG)
        self.eng = self.rt.deserialize_cuda_engine(open(engine_path, "rb").read())
        self.ctx = self.eng.create_execution_context()
        self.bufs = {}
        for i in range(self.eng.num_io_tensors):
            n = self.eng.get_tensor_name(i)
            shp = tuple(self.eng.get_tensor_shape(n))
            self.bufs[n] = torch.zeros(shp, device="cuda", dtype=torch.float32)
            self.ctx.set_tensor_address(n, self.bufs[n].data_ptr())
        self.stream = torch.cuda.Stream()

    def __call__(self, x):
        torch.cuda.current_stream().synchronize()
        with torch.cuda.stream(self.stream):
            self.bufs["pixel_values"].copy_(x)
            self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return self.bufs["predicted_depth"].clone()

    def times(self, iters=60, warm=10):
        """Per-iteration GPU times in ms (CUDA events around execute_async_v3)."""
        out = []
        with torch.cuda.stream(self.stream):
            for i in range(warm + iters):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(self.stream)
                self.ctx.execute_async_v3(self.stream.cuda_stream)
                b.record(self.stream)
                b.synchronize()
                if i >= warm:
                    out.append(a.elapsed_time(b))
        return out

    def time(self, iters=300, warm=50):
        ms = []
        with torch.cuda.stream(self.stream):
            for i in range(warm + iters):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(self.stream)
                self.ctx.execute_async_v3(self.stream.cuda_stream)
                b.record(self.stream)
                b.synchronize()
                if i >= warm:
                    ms.append(a.elapsed_time(b))
        ms = np.sort(np.array(ms))
        return {"min": float(ms[0]), "p50": float(np.percentile(ms, 50)), "p99": float(np.percentile(ms, 99))}


def make_model(arch, ckpt=None):
    from .student import Student, load_student
    if ckpt:
        return load_student(ckpt, "cpu")[0]
    if arch.startswith("da3"):
        from .da3 import DA3Mono, export_patches
        export_patches()
        return DA3Mono(arch)
    return Student(arch, pretrained=False)


def gpu_busy():
    try:
        import subprocess
        o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.strip()
        return o
    except OSError:
        return "?"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="da2s")
    ap.add_argument("--ckpt")
    ap.add_argument("--onnx", help="benchmark this ONNX (its own static size) instead of exporting")
    ap.add_argument("--res", default="518x294", help="comma list of WxH")
    ap.add_argument("--int8", action="store_true", help="also build INT8 (fp16 fallback) with entropy calibration")
    ap.add_argument("--calib", default=os.path.expanduser("~/.cache/refrakt/datasets/tf2"), help="frame dir(s), comma list")
    ap.add_argument("--calib-n", type=int, default=256)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--out-dir", default=os.path.expanduser("~/.cache/refrakt/train-multi/bench"))
    ap.add_argument("--json", help="append results (jsonl)")
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    jobs = []
    if a.onnx:
        import onnx
        m = onnx.load(a.onnx, load_external_data=False)
        d = m.graph.input[0].type.tensor_type.shape.dim
        jobs.append((os.path.splitext(os.path.basename(a.onnx))[0], a.onnx, d[2].dim_value, d[3].dim_value))
    else:
        model = make_model(a.arch, a.ckpt)
        tag = a.arch if not a.ckpt else os.path.basename(os.path.dirname(a.ckpt))
        for r in a.res.split(","):
            w, h = (int(v) for v in r.split("x"))
            p = os.path.join(a.out_dir, f"{tag}-{w}x{h}.onnx")
            export(model, p, h, w)
            jobs.append((tag, p, h, w))
    for tag, p, h, w in jobs:
        modes = [("fp16", False)] + ([("int8", True)] if a.int8 else [])
        for mode, i8 in modes:
            base = os.path.join(a.out_dir, os.path.splitext(os.path.basename(p))[0])  # never next to an installed model
            eng = base + f".{mode}.engine"
            calib = None
            if i8:
                calib = make_calibrator(calib_batches(a.calib, h, w, a.calib_n), base + ".calib")
            build(p, eng, fp16=True, int8=i8, calib=calib)
            r = Runner(eng).time(a.iters)
            rec = {"model": tag, "res": f"{w}x{h}", "mode": mode, **{k: round(v, 3) for k, v in r.items()},
                   "gpu_util_mem": gpu_busy(), "engine": eng}
            print(json.dumps(rec), flush=True)
            if a.json:
                open(a.json, "a").write(json.dumps(rec) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
