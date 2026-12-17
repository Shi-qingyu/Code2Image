#!/usr/bin/env bash
# Dedicated local environment. SAM 3D pins a different PyTorch and Hugging Face Hub.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
prefix="$root/.venv-qwen-image"
python="$prefix/bin/python"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
if [[ -e "$prefix" && ! -f "$prefix/pyvenv.cfg" ]]; then
    echo "Expected a venv in $prefix. Set QWEN_IMAGE_PYTHON to an existing interpreter instead." >&2
    exit 1
fi

portable=("$root"/.python-runtime/cpython-3.12.*/bin/python3.12)
base=python3.12
[[ ! -x "${portable[0]}" ]] || base="${portable[0]}"
base="${QWEN_IMAGE_BASE_PYTHON:-$base}"
packages=(torch==2.14.1 torchvision==0.29.2 diffusers==0.41.0 transformers==5.20.2
          accelerate==1.15.0 pillow safetensors sentencepiece protobuf)
uv_bin="${UV_BIN:-uv}"
if command -v "$uv_bin" >/dev/null; then
    [[ -x "$python" ]] || "$uv_bin" venv --python "$base" "$prefix"
    "$uv_bin" pip install --python "$python" "${packages[@]}"
else
    [[ -x "$python" ]] || "$base" -m venv "$prefix"
    "$python" -m pip install "${packages[@]}"
fi
printf 'QWEN_IMAGE_PYTHON=%s\n' "$python"
