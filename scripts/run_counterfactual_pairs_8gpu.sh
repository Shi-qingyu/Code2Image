#!/usr/bin/env bash
# bash scripts/run_counterfactual_pairs_8gpu.sh                 # set up and run
# bash scripts/run_counterfactual_pairs_8gpu.sh --install       # set up only
# bash scripts/run_counterfactual_pairs_8gpu.sh --install --h3  # include local SGLang
# bash scripts/run_counterfactual_pairs_8gpu.sh --skip-install --h3
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export no_proxy="${no_proxy:-${NO_PROXY:-}},127.0.0.1,localhost"
export NO_PROXY="$no_proxy"

# Resolve the selected devices and service before starting any installers.
mode=auto
use_h3=false
replay=false
external=false
args=()
while (( $# )); do
    case "$1" in
        --install|--skip-install)
            if [[ "$mode" != auto && "$mode" != "$1" ]]; then
                echo "Choose either --install or --skip-install." >&2
                exit 2
            fi
            mode="$1"
            ;;
        --h3) use_h3=true; args+=("$1") ;;
        --replay-motion|--replay-motion=*) replay=true; args+=("$1") ;;
        --ref2va-url|--ref2va-url=*) external=true; args+=("$1") ;;
        --devices) export CUDA_VISIBLE_DEVICES="${2:?--devices needs a GPU list}"; shift ;;
        --devices=*) export CUDA_VISIBLE_DEVICES="${1#*=}" ;;
        --sglang) export SGLANG_BIN="${2:?--sglang needs an executable}"; shift ;;
        --sglang=*) export SGLANG_BIN="${1#*=}" ;;
        -h|--help)
            cat <<'HELP'
Usage: bash scripts/run_counterfactual_pairs_8gpu.sh [options]
  Default           Install missing dependencies and generate six pairs.
  --install         Prepare environments only. Add --h3 for local MiniMax-H3.
  --skip-install    Run with existing environments, without package installation.
  --base DIR        Registered ball scene (outputs/genesis_ball_v2).
  --out DIR         Output directory (outputs/counterfactual_pairs).
  --replay-motion DIR
                    Re-light saved genesis_ball_v2 poses on CPU. Defaults to
                    outputs/counterfactual_pairs_v2. No new simulation or controls.
  --devices IDS     Eight comma-separated GPU IDs (default CUDA_VISIBLE_DEVICES).
  --seed N          Shared seed (42).
  --controls        Save masks, depth and flow.
  --h3              Also run Ref2VA. Use --ref2va-url URL for a shared service.
  H3 options        --sglang PATH --model PATH --port N --tp N --steps N
                    --startup-timeout N --request-timeout N
Existing interpreters can be selected with PYTHON, GENESIS_PYTHON and SAM3D_PYTHON.
Use UV_BIN to select uv, or use pip with Python 3.11/3.12. Model weights and
registered scene assets are separate from the environment installation.
HELP
            exit 0 ;;
        *) args+=("$1") ;;
    esac
    shift
done

python_bin="${PYTHON:-$PWD/.venv/bin/python}"
genesis="${GENESIS_PYTHON:-${GENESIS_ENV:-$PWD/.venv-genesis}/bin/python}"
renderer="${SAM3D_PYTHON:-${SAM3D_ENV:-$PWD/.venv-sam3d}/bin/python}"
uv_bin="${UV_BIN:-uv}"

has_modules() {
    local python="$1"
    shift
    command -v "$python" >/dev/null && "$python" -c '
from importlib.util import find_spec
import sys
sys.exit(0 if all(find_spec(name) for name in sys.argv[1:]) else 1)
' "$@"
}

install_packages() {
    local python="$1"
    shift
    if command -v "$uv_bin" >/dev/null; then
        "$uv_bin" pip install --python "$python" "$@"
    else
        has_modules "$python" pip || "$python" -m ensurepip
        "$python" -m pip install "$@"
    fi
}

if [[ "$mode" != --skip-install ]]; then
    # Only the project-managed launcher and workers receive new packages.
    # An explicitly supplied interpreter is a pre-provisioned environment.
    if [[ -z "${PYTHON:-}" ]] && ! has_modules "$python_bin" numpy pybullet imageio_ffmpeg PIL plyfile; then
        if [[ -e .venv && ! -f .venv/pyvenv.cfg ]]; then
            echo "Existing .venv is not a Python virtual environment. Set PYTHON to a prepared interpreter." >&2
            exit 1
        fi
        if [[ ! -x "$python_bin" ]]; then
            portable=("$PWD"/.python-runtime/cpython-3.{11,12}.*/bin/python3.1[12])
            base=python3.11
            for candidate in "${portable[@]}" python3.11 python3.12; do
                if command -v "$candidate" >/dev/null; then
                    base="$candidate"
                    break
                fi
            done
            base="${PAIRS_BASE_PYTHON:-$base}"
            if command -v "$uv_bin" >/dev/null; then
                "$uv_bin" venv --python "$base" "$PWD/.venv"
            else
                "$base" -m venv "$PWD/.venv"
            fi
        fi
        echo "Installing the pair launcher and FFmpeg"
        install_packages "$python_bin" -r requirements.txt
    fi
    if [[ "$replay" == false && -z "${GENESIS_PYTHON:-}" ]] && ! has_modules "$genesis" genesis torch numpy; then
        echo "Installing the Genesis GPU worker"
        GENESIS_BASE_PYTHON="${GENESIS_BASE_PYTHON:-$python_bin}" bash scripts/setup_genesis_gpu.sh
    fi
    if [[ "$replay" == false && -n "${SAM3D_ENV:-}" && -z "${SAM3D_PYTHON:-}" ]] &&
       ! has_modules "$renderer" gsplat torch numpy PIL; then
        bash scripts/setup_sam3d_gpu.sh
    fi
fi

# Only the renderer is needed for a registered scene. Prefer the existing
# SAM 3D worker. On a fresh node share the Genesis CUDA torch installation.
if [[ "$replay" == false && -z "${SAM3D_PYTHON:-}" && -z "${SAM3D_ENV:-}" ]] &&
   ! has_modules "$renderer" gsplat torch numpy PIL; then
    renderer="$genesis"
    if [[ "$mode" != --skip-install ]] && ! has_modules "$renderer" gsplat PIL; then
        if [[ -n "${GENESIS_PYTHON:-}" ]]; then
            echo "Set SAM3D_PYTHON to a gsplat environment or unset GENESIS_PYTHON for managed setup." >&2
            exit 1
        fi
        echo "Installing gsplat in the Genesis environment"
        install_packages "$renderer" pillow ninja packaging setuptools wheel
        # Same source revision as SAM 3D Objects, built against the installed torch.
        PATH="$(dirname "$renderer"):$PATH" MAX_JOBS="${MAX_JOBS:-4}" \
            install_packages "$renderer" --no-build-isolation \
            "gsplat @ git+https://github.com/nerfstudio-project/gsplat.git@2323de5905d5e90e035f792fe65bad0fedd413e7"
    fi
fi
export GENESIS_PYTHON="$genesis" SAM3D_PYTHON="$renderer"

if [[ "$mode" != --skip-install ]]; then
    has_modules "$python_bin" numpy pybullet imageio_ffmpeg PIL plyfile || {
        echo "Missing launcher dependencies in $python_bin. Unset PYTHON to use managed setup." >&2
        exit 1
    }
fi
if [[ "$mode" != --skip-install && "$replay" == false ]]; then
    has_modules "$genesis" genesis torch numpy || {
        echo "Missing Genesis dependencies in $genesis. Unset GENESIS_PYTHON to use managed setup." >&2
        exit 1
    }
    has_modules "$renderer" gsplat torch numpy PIL || {
        echo "Missing renderer dependencies in $renderer. Set SAM3D_PYTHON to a gsplat interpreter." >&2
        exit 1
    }
fi
if [[ "$mode" != --skip-install && "$use_h3" == true && "$external" == false ]]; then
    SGLANG_MIN_GPUS=8 bash scripts/setup_sglang_gpu.sh
fi
if [[ "$mode" == --install ]]; then
    printf 'Launcher: %s\nGenesis: %s\nRenderer: %s\n' "$python_bin" "$genesis" "$renderer"
    exit 0
fi
exec "$python_bin" -u -m code2image.bench.counterfactual "${args[@]}"
