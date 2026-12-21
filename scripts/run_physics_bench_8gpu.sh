#!/usr/bin/env bash
# bash scripts/run_physics_bench_8gpu.sh phyworldbench all --subset pilot28 --out outputs/world_pilot
# bash scripts/run_physics_bench_8gpu.sh all infer
# bash scripts/run_physics_bench_8gpu.sh all score
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export no_proxy="${no_proxy:-${NO_PROXY:-}},127.0.0.1,localhost"
export NO_PROXY="$no_proxy"
exec "${PYTHON:-.venv/bin/python}" -u -m code2image.bench.physics "$@"
