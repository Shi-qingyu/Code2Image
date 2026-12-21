#!/usr/bin/env bash
# bash scripts/run_h3_phycove_8gpu.sh --install       # install/reuse SGLang and exit
# bash scripts/run_h3_phycove_8gpu.sh --check         # check only, no installation or generation
# bash scripts/run_h3_phycove_8gpu.sh                 # both subsets, resume existing results
# bash scripts/run_h3_phycove_8gpu.sh --subset real --limit 2 --out outputs/h3_real
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export no_proxy="${no_proxy:-${NO_PROXY:-}},127.0.0.1,localhost"
export NO_PROXY="$no_proxy"

# The HTTP client only needs Python 3.10+. SGLang runs in its own environment.
python_bin="${PYTHON:-python3}"
if [[ -z "${PYTHON:-}" ]]; then
    for candidate in .venv/bin/python "${SGLANG_ENV:-.venv-sglang}/bin/python" .python-runtime/cpython-3.12.*/bin/python3.12; do
        if [[ -x "$candidate" ]]; then
            python_bin="$candidate"
            break
        fi
    done
fi
exec "$python_bin" -u -m code2image.bench.phycove "$@"
