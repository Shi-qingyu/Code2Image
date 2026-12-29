#!/usr/bin/env bash
# Matched comparison on the published compound drafts. No GPT or simulator jobs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM=false
exec "${PYTHON:-.venv/bin/python}" -u -m code2image.bench.phycove_noise "$@"
