#!/usr/bin/env bash
# Keyframe reconstruction and one simulation per edit. --workflow fitted restores M1-M7.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-.venv/bin/python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export no_proxy="${no_proxy:-${NO_PROXY:-}},127.0.0.1,localhost"
export NO_PROXY="$no_proxy"
# Some compute-only images lack libGL even though cv2 and pygel3d link to it.
# Only use the repo's bundled Mesa loader when the system loader is absent.
if ! "$python_bin" -c 'import ctypes; ctypes.CDLL("libGL.so.1")' 2>/dev/null; then
    for loader in .venv-sam3d/nsight-compute-*/host/*/Mesa/libGL.so.1; do
        [[ -f "$loader" ]] || continue
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$PWD/${loader%/*}"
        break
    done
fi
exec "$python_bin" -u -m code2image.video_edit run --workflow direct --stop-after refine "$@"
