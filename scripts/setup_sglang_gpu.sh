#!/usr/bin/env bash
# Optional local server environment for both Qwen3-VL and MiniMax-H3.
set -euo pipefail

if [[ $# -gt 1 || ( $# -eq 1 && $1 != --check && $1 != --help ) ]]; then
    echo "Usage: bash scripts/setup_sglang_gpu.sh [--check]" >&2
    exit 2
fi
if [[ "${1:-}" == --help ]]; then
    cat <<'HELP'
bash scripts/setup_sglang_gpu.sh          Reuse SGLang or install it in an isolated venv.
bash scripts/setup_sglang_gpu.sh --check  Check an existing install on a GPU node.
Set SGLANG_BIN to an existing executable or SGLANG_ENV to a venv directory.
By default, check <project>/.venv-sglang, then PATH before creating the project venv.
New installs use SGLANG_VERSION (default 1.0.0), Python 3.12 (SGLANG_BASE_PYTHON)
and uv (UV_BIN) or pip. Install missing ffmpeg and ffprobe in the managed venv.
SGLANG_MIN_GPUS sets the minimum number of visible CUDA devices (default 1).
HELP
    exit 0
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
prefix="$(realpath -m "${SGLANG_ENV:-$root/.venv-sglang}")"
binary="$prefix/bin/sglang"
if [[ -n "${SGLANG_BIN:-}" ]]; then
    binary="$(type -P "$SGLANG_BIN")" || { echo "Missing SGLANG_BIN: $SGLANG_BIN" >&2; exit 1; }
elif [[ -z "${SGLANG_ENV:-}" && ! -x "$binary" ]] && type -P sglang >/dev/null; then
    binary="$(type -P sglang)"
fi
[[ "$binary" == /* ]] || binary="$PWD/$binary"
export PATH="$(dirname "$binary"):$PATH"

packages=()
if [[ ! -x "$binary" ]]; then
    if [[ "${1:-}" == --check || -n "${SGLANG_BIN:-}" ]]; then
        echo "Missing SGLang executable: $binary" >&2
        exit 1
    fi
    if [[ -e "$prefix" && ! -f "$prefix/pyvenv.cfg" ]]; then
        echo "Choose a new SGLANG_ENV. $prefix exists and is not a Python venv." >&2
        exit 1
    fi
    # Let the release pin its matching CUDA PyTorch and sgl_kernel wheels.
    packages+=("sglang[diffusion]==${SGLANG_VERSION:-1.0.0}")
fi
install_media=false
if [[ "${1:-}" != --check && -z "${SGLANG_BIN:-}" && "$binary" == "$prefix/bin/sglang" ]] &&
   { ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; }; then
    packages+=(ffmpeg-binaries-compat==1.1.0)
    install_media=true
fi
if (( ${#packages[@]} )); then
    portable=("$root"/.python-runtime/cpython-3.12.*/bin/python3.12)
    base=python3.12
    [[ ! -x "${portable[0]}" ]] || base="${portable[0]}"
    base="${SGLANG_BASE_PYTHON:-$base}"
    uv_bin="${UV_BIN:-uv}"
    if command -v "$uv_bin" >/dev/null; then
        [[ -e "$prefix" ]] || "$uv_bin" venv --python "$base" "$prefix"
        "$uv_bin" pip install --python "$prefix/bin/python" --prerelease=allow "${packages[@]}"
    else
        [[ -e "$prefix" ]] || "$base" -m venv "$prefix"
        [[ -x "$prefix/bin/pip" ]] || "$prefix/bin/python" -m ensurepip
        "$prefix/bin/python" -m pip install --pre "${packages[@]}"
    fi
    if [[ "$install_media" == true ]]; then
        # H3 invokes these by name. Expose the wheel's tools only in this venv.
        "$prefix/bin/python" - <<'PY'
from pathlib import Path
import shutil
import sys
import ffmpeg_binaries

ffmpeg_binaries.add_to_path()
for tool in ("ffmpeg", "ffprobe"):
    target = Path(sys.prefix) / "bin" / tool
    if not target.exists() and (source := shutil.which(tool)):
        target.symlink_to(source)
PY
    fi
fi

python="${SGLANG_PYTHON:-$(dirname "$binary")/python}"
command -v "$python" >/dev/null || { echo "Set SGLANG_PYTHON to the interpreter for $binary." >&2; exit 1; }
"$binary" version
for tool in ffmpeg ffprobe; do
    command -v "$tool" >/dev/null || { echo "MiniMax-H3 needs $tool on PATH. Install FFmpeg." >&2; exit 1; }
    "$tool" -version >/dev/null
done
"$python" - <<'PY'
import os
import torch

if not torch.cuda.is_available():
    raise SystemExit("SGLang needs a visible GPU. Check CUDA_VISIBLE_DEVICES and the NVIDIA driver.")
required = int(os.environ.get("SGLANG_MIN_GPUS", "1"))
if torch.cuda.device_count() < required:
    raise SystemExit(f"Expected at least {required} GPUs, CUDA sees {torch.cuda.device_count()}. "
                     "Check CUDA_VISIBLE_DEVICES and the NVIDIA driver.")

import sgl_kernel
import sglang.srt.models.qwen3_vl
import sglang.multimodal_gen.runtime.entrypoints.cli.serve
from sglang.multimodal_gen.runtime.pipelines.minimax_h3_pipeline import MiniMaxH3Pipeline

print(f"Qwen3-VL and MiniMax-H3 imports OK on {torch.cuda.get_device_name(0)}, "
      f"torch {torch.__version__}, CUDA {torch.version.cuda}")
PY
printf 'export SGLANG_BIN=%q\n' "$binary"
