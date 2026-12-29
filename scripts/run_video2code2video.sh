#!/usr/bin/env bash
# PhysCoder only. Compare 53 PhyCoVE cases against their 32 distinct sources.
# Install the PhysCoder runtime once with bash video2code/PhysCoder/setup_env.sh physcoder.
# Use --physcoder-mode baseline for A0 without any agent server (default if unconfigured).
# For agent runs, export PHYSCODER_VLLM_URL and PHYSCODER_VLLM_KEY from serve_qwen.sh
# or pass --physcoder-mode agent --physcoder-vllm /path/to/bin/vllm to start one locally.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/physcoder_env.sh
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM=false
export no_proxy="${no_proxy:-${NO_PROXY:-}},127.0.0.1,localhost"
export NO_PROXY="$no_proxy"
exec "${PYTHON:-.venv/bin/python}" -u -m code2image.bench.video2code2video "$@"
