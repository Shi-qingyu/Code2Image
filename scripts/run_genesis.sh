#!/usr/bin/env bash
# bash scripts/setup_genesis_gpu.sh
# bash scripts/run_genesis.sh --prompt '一颗橡胶球落在桌面上，反弹后向右滚动' --out outputs/bounce
# Inspect or edit outputs/bounce/image_prompt.txt before sending it to Qwen-Image.
# bash scripts/run_genesis.sh --prompt '一颗橡胶球落在桌面上，反弹后向右滚动' --out outputs/bounce --stop-after rewrite
# bash scripts/run_genesis.sh --out outputs/bounce --start-at image --stop-after image --devices 0
# With OPENAI_API_KEY set, --vlm-backend gpt selects GPT for all active VLM stages.
# --image skips rewriting and T2I. --image-prompt '...' skips just the rewrite.
# bash scripts/run_genesis.sh --vlm-backend gpt --image inputs/ball.jpg --prompt '篮球落在桌面上反弹' \
#   --out outputs/ball_gpt --draft-only
# For a Chat Completions gateway, also pass --vlm-api chat --vlm-url https://HOST/v1 --vlm-model MODEL
# bash scripts/run_genesis.sh --image inputs/ball.jpg --prompt '篮球落到桌上，反弹后向右滚动' \
#   --plan examples/genesis_ball.json --program examples/genesis_ball.phys --out outputs/ball --draft-only
# bash scripts/run_genesis.sh --out outputs/ball --start-at simulate --program examples/genesis_soft_ball.phys \
#   --prompt '柔软的球悬停片刻，落在桌上挤压变形后弹起' --draft-only
# bash scripts/run_genesis.sh --out outputs/ball --start-at video
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export no_proxy="${no_proxy:-${NO_PROXY:-}},127.0.0.1,localhost"
export NO_PROXY="$no_proxy"
exec "${PYTHON:-.venv/bin/python}" -u -m code2image genesis "$@"
