#!/usr/bin/env bash
# Score existing MP4s. No H3 service or network judge is started by default.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
exec "${PYTHON:-.venv/bin/python}" -u -m code2image.bench.phycove_score "$@"
