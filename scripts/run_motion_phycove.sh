#!/usr/bin/env bash
# Run the three examples or use --all for both PhyCoVE splits with CPU tracking.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
for arg in "$@"; do
    if [[ ( "$arg" == "--all" || "$arg" == "--case" || "$arg" == --case=* ) && -x .venv-videocoder/bin/python ]]; then
        # This environment also provides headless OpenCV for source tracking.
        python_bin="${PYTHON:-.venv-videocoder/bin/python}"
    fi
done
if ! command -v bwrap >/dev/null && [[ -x .python-runtime/videocoder/mesa/bin/bwrap ]]; then
    export PATH="$PWD/.python-runtime/videocoder/mesa/bin:$PATH"
fi
exec "${python_bin:-${PYTHON:-.venv/bin/python}}" -u -m code2image.video_edit.motion.phycove "$@"
