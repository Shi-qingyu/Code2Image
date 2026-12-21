#!/usr/bin/env bash
# First use on a GPU node: bash scripts/run_qwen_sam3d.sh --setup --device 0
# Later runs: bash scripts/run_qwen_sam3d.sh --out outputs/qwen_sam3d --device 0
# QWEN_IMAGE_PYTHON and SAM3D_PYTHON may be different CUDA environments.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${PYTHON:-.venv/bin/python}" -u -m code2image.qwen_sam3d "$@"
