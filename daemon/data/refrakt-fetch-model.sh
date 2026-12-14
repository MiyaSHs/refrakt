#!/bin/sh
# SPDX-License-Identifier: MIT-0
# refrakt-fetch-model: install depth models for refraktd into ~/.local/share/refrakt/models.
#   refrakt-fetch-model [--force] [NAME...]   default NAME: da2-small
#   refrakt-fetch-model --list
#   refrakt-fetch-model --trt-libs            pip TensorRT libs -> ~/.cache/refrakt/trt-venv (enables refraktd's TensorRT EP)
# Registry (keep in sync with daemon/src/model_registry.h):
#   da2-small          Depth Anything V2 Small, Apache-2.0, ready ONNX download
#   moge2-vits-normal  MoGe-2 ViT-S normal, MIT, exported locally (needs ml/ venv + torch)
#   da3-small          Depth Anything 3 Small, Apache-2.0, exported locally (needs ml/ venv + torch)
#   refrakt-depth-tf2-v0  refrakt's own student (DA2-S fine-tuned on TF2 engine depth), local only:
#                      trained + exported with ml/ (ml/README.md); never downloaded
#   refrakt-depth-best / refrakt-depth-fast  latest promoted multi-game students (quality / fast track),
#                      local only: written by ml/refrakt_ml/promote.py (symlinks to refrakt-depth[-fast]-vN.onnx)
# Use one: refraktd --model NAME   (or REFRAKT_DEPTH_MODEL=NAME)
set -eu
dest="${XDG_DATA_HOME:-$HOME/.local/share}/refrakt/models"
force=0

file_of() {
  case "$1" in
    da2-small) echo depth-anything-v2-small.onnx ;;
    moge2-vits-normal) echo moge-2-vits-normal-518x294.onnx ;;
    da3-small) echo da3-small-518x294.onnx ;;
    refrakt-depth-tf2-v0|refrakt-tf2|tf2) echo refrakt-depth-tf2-v0.onnx ;;
    refrakt-depth-best) echo refrakt-depth-best.onnx ;;
    refrakt-depth-fast) echo refrakt-depth-fast.onnx ;;
    *) return 1 ;;
  esac
}

ml_dir() {
  if [ -n "${REFRAKT_ML_DIR:-}" ]; then echo "$REFRAKT_ML_DIR"; return; fi
  here=$(cd "$(dirname "$0")" && pwd)
  for d in "$here/../../ml" "${REFRAKT_SOURCE:-/nonexistent}/ml"; do
    if [ -f "$d/refrakt_ml/export_zoo.py" ]; then (cd "$d" && pwd); return; fi
  done
  echo "refrakt-fetch-model: cannot find the refrakt ml/ tools; set REFRAKT_ML_DIR=<repo>/ml" >&2
  return 1
}

fetch_da2() {
  file="$dest/depth-anything-v2-small.onnx"
  url="https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
  curl -fL --retry 3 -o "$file.part" "$url"
  mv "$file.part" "$file"
  cat > "$dest/LICENSE.depth-anything-v2-small.txt" <<'TXT'
Depth Anything V2 Small - Apache License 2.0
https://huggingface.co/depth-anything/Depth-Anything-V2-Small
ONNX export: https://huggingface.co/onnx-community/depth-anything-v2-small
TXT
}

export_model() {  # $1 name, $2 file
  ml=$(ml_dir)
  py="${REFRAKT_ML_PY:-$HOME/.cache/refrakt/ml-venv/bin/python}"
  if [ ! -x "$py" ]; then
    echo "refrakt-fetch-model: $py missing; run $ml/setup_venv.sh first" >&2
    return 1
  fi
  # proj-bench HF cache if present (weights already there), else the default HF cache.
  if [ -z "${HF_HOME:-}" ] && [ -d "$HOME/.cache/proj-bench/hf" ]; then export HF_HOME="$HOME/.cache/proj-bench/hf"; fi
  (cd "$ml" && CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-}" "$py" -m refrakt_ml.export_zoo "$1" "$dest/$2.part.onnx")
  mv "$dest/$2.part.onnx" "$dest/$2"
  base=$(basename "$2" .onnx)
  [ -f "$dest/$2.part.json" ] && mv "$dest/$2.part.json" "$dest/$base.json"
  [ -f "$dest/$2.part.onnx.data" ] && mv "$dest/$2.part.onnx.data" "$dest/$2.data"
  case "$1" in
    moge2-vits-normal) printf 'MoGe-2 ViT-S normal - MIT License\nhttps://huggingface.co/Ruicheng/moge-2-vits-normal\nhttps://github.com/microsoft/MoGe\n' > "$dest/LICENSE.$base.txt" ;;
    da3-small) printf 'Depth Anything 3 Small - Apache License 2.0\nhttps://huggingface.co/depth-anything/DA3-SMALL\n' > "$dest/LICENSE.$base.txt" ;;
  esac
}

trt_libs() {
  command -v uv >/dev/null || { echo "uv not found (https://docs.astral.sh/uv/)" >&2; exit 1; }
  v="$HOME/.cache/refrakt/trt-venv"
  [ -x "$v/bin/python" ] || uv venv -q -p 3.12 "$v"
  # ONNX Runtime 1.2x/1.3x TensorRT EP links libnvinfer.so.10: stay on TensorRT 10.
  uv pip install -p "$v/bin/python" "tensorrt-cu13-libs>=10,<11"
  echo "TensorRT libs in $v; refraktd picks them up automatically (engine cache: ~/.cache/refrakt/trt)"
}

names=""
for a in "$@"; do
  case "$a" in
    --force) force=1 ;;
    --list)
      for n in da2-small moge2-vits-normal da3-small refrakt-depth-tf2-v0 refrakt-depth-best refrakt-depth-fast; do
        f=$(file_of "$n"); s=missing; [ -s "$dest/$f" ] && s=installed
        case "$n" in refrakt-*) if [ "$s" = missing ]; then s="missing (local model: train + export with ml/)"; else s="installed (local)"; fi ;; esac
        printf '%-20s %-36s %s\n' "$n" "$f" "$s"
      done
      exit 0 ;;
    --trt-libs) trt_libs; exit 0 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) names="$names $a" ;;
  esac
done
[ -n "$names" ] || names=da2-small
mkdir -p "$dest"
for n in $names; do
  f=$(file_of "$n") || { echo "refrakt-fetch-model: unknown model $n (see --list)" >&2; exit 2; }
  if [ -s "$dest/$f" ] && [ "$force" = 0 ]; then echo "$dest/$f already present"; continue; fi
  case "$n" in
    da2-small) fetch_da2 ;;
    refrakt-depth-tf2-v0|refrakt-tf2|tf2)
      echo "refrakt-fetch-model: $n is a local model (trained on your own captures, see ml/README.md)." >&2
      echo "  install: python -m refrakt_ml.export_onnx RUN/student.pt $dest/$f --h 294 --w 518" >&2
      exit 3 ;;
    refrakt-depth-best|refrakt-depth-fast)
      echo "refrakt-fetch-model: $n is a local model, installed by ml/refrakt_ml/promote.py (multi-game training)." >&2
      exit 3 ;;
    *) export_model "$n" "$f" ;;
  esac
  echo "installed $dest/$f"
done
