#!/usr/bin/env bash
# Install the inference dependencies from the SAM 3D Objects checkout.
set -euo pipefail

if [[ $# -gt 1 || ( $# -eq 1 && ${1:-} != --check && ${1:-} != --help ) ]]; then
    echo "Usage: bash scripts/setup_sam3d_gpu.sh [--check]" >&2
    exit 2
fi
if [[ "${1:-}" == --help ]]; then
    cat <<'HELP'
bash scripts/setup_sam3d_gpu.sh          Create or resume the SAM 3D GPU environment.
bash scripts/setup_sam3d_gpu.sh --check  Validate an existing interpreter and GPU.
SAM3D_ENV sets the Conda prefix (default <project>/.venv-sam3d).
SAM3D_PYTHON overrides the interpreter in --check mode only.
SAM3D_REPO, SAM3D_CONFIG, CONDA_EXE and MAX_JOBS are optional.
CUDA targets are detected from visible devices. SAM3D_CUDA_ARCH_LIST overrides this.
HELP
    exit 0
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo="$(realpath -m "${SAM3D_REPO:-$root/third_party/sam-3d-objects}")"
prefix="$(realpath -m "${SAM3D_ENV:-$root/.venv-sam3d}")"
config="$(realpath -m "${SAM3D_CONFIG:-$repo/checkpoints/hf/pipeline.yaml}")"
python="$prefix/bin/python"
if [[ "${1:-}" == --check && -n "${SAM3D_PYTHON:-}" ]]; then
    python="$(command -v "$SAM3D_PYTHON")" || { echo "Missing SAM3D_PYTHON: $SAM3D_PYTHON" >&2; exit 1; }
    [[ "$python" == /* ]] || python="$PWD/$python"
fi
[[ -f "$repo/notebook/inference.py" ]] || { echo "Missing SAM 3D checkout: $repo" >&2; exit 1; }
[[ -f "$config" ]] || { echo "Missing $config. See docs/sam3d.md" >&2; exit 1; }
cd "$repo"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 GRADIO_ANALYTICS_ENABLED=False MPLBACKEND=Agg
# Some GPU containers inject a different Python environment's libtorch.
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    IFS=: read -ra paths <<< "$LD_LIBRARY_PATH"
    clean=()
    for path in "${paths[@]}"; do
        [[ "${path%/}" == */torch/lib ]] || clean+=("$path")
    done
    LD_LIBRARY_PATH="$(IFS=:; echo "${clean[*]}")"
    export LD_LIBRARY_PATH
fi

configure_cuda_build() {
    # Container images can advertise targets (e.g. 10.0) that torch 2.5's
    # extension builder rejects. Let PyTorch select the visible SMs and PTX.
    if [[ -n "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
        printf 'Ignoring container TORCH_CUDA_ARCH_LIST=%s for SAM 3D\n' "$TORCH_CUDA_ARCH_LIST"
    fi
    unset TORCH_CUDA_ARCH_LIST
    if [[ -n "${SAM3D_CUDA_ARCH_LIST:-}" ]]; then
        export TORCH_CUDA_ARCH_LIST="$SAM3D_CUDA_ARCH_LIST"
    fi
    # Conda-forge puts CUDA headers under targets/, while nvcc is in bin/.
    local toolkit="${python%/bin/*}"
    if [[ -f "$toolkit/targets/x86_64-linux/include/cuda_runtime.h" ]]; then
        export CUDA_HOME="$toolkit" CUDA_INC_PATH="$toolkit/targets/x86_64-linux/include"
    fi
}

check_sam3d() {
    [[ -x "$python" ]] || { echo "Missing SAM 3D interpreter: $python" >&2; exit 1; }
    "$python" - "$config" <<'PY'
import os
from pathlib import Path
import sys

os.environ["CONDA_PREFIX"] = sys.prefix
sys.path.insert(0, str(Path.cwd() / "notebook"))
import torch
if not torch.cuda.is_available():
    sys.exit("SAM 3D requires a visible CUDA GPU. Check CUDA_VISIBLE_DEVICES and the driver.")
from inference import Inference
from moge.model.v1 import MoGeModel
from omegaconf import OmegaConf
from pytorch3d.ops import knn_points
import spconv.pytorch
import gsplat
import flash_attn
import xformers.ops

config = Path(sys.argv[1])
cfg = OmegaConf.load(config)
paths = [config.parent / value for key, value in cfg.items()
         if key.endswith(("_config_path", "_ckpt_path")) and value]
depth = OmegaConf.select(cfg, "depth_model.model.pretrained_model_name_or_path")
if depth and depth.endswith(".pt"):
    paths.append(Path(depth))
for key in ("ss_generator_config_path", "slat_generator_config_path"):
    generator = OmegaConf.load(config.parent / cfg[key])
    for model, _ in generator.module.condition_embedder.backbone.embedder_list:
        if model.get("source") == "local":
            paths.append(Path(model.repo_or_dir) / "hubconf.py")
for path in paths:
    if not path.is_file() or not path.stat().st_size:
        sys.exit(f"Missing or empty SAM 3D file: {path}")
# Importing pytorch3d alone also succeeds for a build without CUDA kernels.
x = torch.zeros(1, 2, 3, device="cuda")
knn_points(x, x, K=1)
torch.cuda.synchronize()
print(f"SAM 3D dependencies OK on {torch.cuda.get_device_name(0)} with PyTorch {torch.__version__}")
print(f"SAM3D_PYTHON={sys.executable}")
PY
}

if [[ "${1:-}" == --check || -f "$prefix/.code2image-sam3d-ready" ]]; then
    configure_cuda_build
    check_sam3d
    exit 0
fi

conda_exe="${CONDA_EXE:-$(type -P conda || true)}"
if [[ -z "$conda_exe" ]]; then
    conda_exe=/mnt/geminihzceph/qingyushi/miniconda3/bin/conda
fi
[[ -x "$conda_exe" ]] || { echo "Set CONDA_EXE to the path to conda." >&2; exit 1; }
if [[ ! -f "$prefix/conda-meta/history" ]]; then
    [[ ! -e "$prefix" ]] || { echo "Choose a new SAM3D_ENV. $prefix already exists." >&2; exit 1; }
    # Conda checks configured channels before "env create" reads the YAML.
    # Pass the upstream flat list of pinned packages to "create" so that
    # --override-channels also applies to the pre-command hooks on older Conda.
    mapfile -t specs < <(sed -n '/^dependencies:/,$s/^  - //p' environments/default.yml)
    (( ${#specs[@]} )) || { echo "No Conda dependencies in environments/default.yml" >&2; exit 1; }
    "$conda_exe" create --yes --prefix "$prefix" --no-default-packages \
        --override-channels --channel conda-forge "${specs[@]}"
fi
# The compiler activation hooks set variables that are not always defined.
set +u
activation="$("$conda_exe" shell.bash activate "$prefix")"
eval "$activation"
set -u
export CUDA_HOME="$prefix" MAX_JOBS="${MAX_JOBS:-4}"
configure_cuda_build
export PIP_DISABLE_PIP_VERSION_CHECK=1
cuda_index=https://download.pytorch.org/whl/cu121
torch_packages=(torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121)
"$python" -m pip install --index-url "$cuda_index" "${torch_packages[@]}"
"$python" - <<'PY'
import os
import sys
import torch

if not torch.cuda.is_available():
    sys.exit("CUDA not available. Rerun on a GPU node.")
major, minor = torch.cuda.get_device_capability(0)
gpu = f"{torch.cuda.get_device_name(0)} (SM {major}.{minor})"
print(f"SAM 3D: {gpu}, torch {torch.__version__}, "
      f"TORCH_CUDA_ARCH_LIST={os.getenv('TORCH_CUDA_ARCH_LIST', 'auto')}", flush=True)
# A visible device alone does not guarantee that this PyTorch wheel can run kernels.
try:
    torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()
except RuntimeError as exc:
    sys.exit(f"CUDA kernel failed on {gpu} with torch {torch.__version__}: {exc}\n"
             "For an unsupported GPU use a compatible GPU node (e.g. H20) or set "
             "SAM3D_PYTHON to an environment built for this GPU.")
PY

# Run directly from the official source tree, installing its inference imports
# without the training, cloud-service and developer tooling extras.
mapfile -t core < <(grep -Ei '^(astor|easydict|fvcore|hydra-core|igraph|lightning|loguru|moge|open3d|opencv-python|optree|pymeshfix|spconv-cu121|timm|xatlas|xformers)(==| @ )' requirements.txt)
"$python" -m pip install --extra-index-url "$cuda_index" "${torch_packages[@]}" \
    "${core[@]}" 'numpy==1.26.4' 'huggingface-hub<1' 'gradio==5.49.0' \
    'plyfile==1.1.3' pyvista plotly trimesh imageio safetensors ninja psutil einops ipywidgets \
    scipy pillow matplotlib tqdm
# PyTorch3D, FlashAttention and gsplat need the already installed torch at build time.
"$python" -m pip install --no-build-isolation -r requirements.p3d.txt
"$python" -m pip install --no-build-isolation \
    --find-links https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html \
    -r requirements.inference.txt
"$python" patching/hydra
check_sam3d
touch "$prefix/.code2image-sam3d-ready"
