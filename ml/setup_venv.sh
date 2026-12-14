#!/usr/bin/env bash
# SPDX-License-Identifier: MIT-0
# Creates ~/.cache/refrakt/ml-venv. If the depth-benchmark venv (~/.cache/proj-bench/venv: torch cu130,
# MoGe, Depth-Anything-3) exists it is layered underneath via a .pth file (no second torch download);
# otherwise torch and the teacher code must be installed by hand (see README).
set -euo pipefail
V="${REFRAKT_ML_VENV:-$HOME/.cache/refrakt/ml-venv}"
BENCH="${PROJ_BENCH:-$HOME/.cache/proj-bench}"
command -v uv >/dev/null || { echo "uv not found (https://docs.astral.sh/uv/)"; exit 1; }
if [ -x "$BENCH/venv/bin/python3.12" ]; then
  export UV_CACHE_DIR="$BENCH/uv-cache"
  uv venv -q --python "$BENCH/venv/bin/python3.12" "$V"
  SP=$("$V/bin/python" -c "import site; print(site.getsitepackages()[0])")
  printf '%s\n' "$BENCH/venv/lib/python3.12/site-packages" "$BENCH/src/MoGe" "$BENCH/src/Depth-Anything-3/src" > "$SP/zz-proj-bench.pth"
  uv pip install -q --python "$V/bin/python" --no-deps transformers tokenizers regex onnx onnxscript onnx-ir protobuf ml_dtypes onnxruntime
else
  uv venv -q --python 3.12 "$V"
  uv pip install -q --python "$V/bin/python" torch torchvision numpy pillow opencv-python-headless transformers onnx onnxscript onnxruntime
  echo "teachers: install MoGe (MIT) and Depth-Anything-3 (Apache) into $V for refrakt_ml.label"
fi
"$V/bin/python" -c "import torch, transformers, onnx; print('ok: torch', torch.__version__, 'cuda', torch.cuda.is_available())"
