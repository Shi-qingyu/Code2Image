#!/usr/bin/env bash
# Source-only MSPR validation. One isolated process per instruction.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-.venv/bin/python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export GPT_MODEL="${GPT_MODEL:-gpt-6.3-astra}"

# Some compute nodes have a Mesa loader only in the SAM 3D environment.
if ! "$python_bin" -c 'import ctypes; ctypes.CDLL("libGL.so.1")' 2>/dev/null; then
    for loader in .venv-sam3d/nsight-compute-*/host/*/Mesa/libGL.so.1; do
        [[ -f "$loader" ]] || continue
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$PWD/${loader%/*}"
        break
    done
fi
exec "$python_bin" -u -m code2image.mspr.validate "$@"
