#!/usr/bin/env bash
# Run from any directory. CUDA_VISIBLE_DEVICES controls generation and scoring.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM=false
export GPT_MODEL="${GPT_MODEL:-gpt-6.3-astra}"
exec "${PYTHON:-.venv/bin/python}" -u -m code2image.bench.phycove_bottom53 "$@"
