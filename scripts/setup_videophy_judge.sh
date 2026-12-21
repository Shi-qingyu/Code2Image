#!/usr/bin/env bash
# VideoPhy-1 / VideoCon-Physics. The same isolated environment serves all GPU workers.
set -euo pipefail

if [[ "${1:-}" == --help ]]; then
    cat <<'HELP'
bash scripts/setup_videophy_judge.sh
Create .venv-videophy with the CUDA 12.8 wheels and fetch missing VideoPhy assets.
VIDEOPHY_ENV, VIDEOPHY_BASE_PYTHON and UV_BIN customize the installation.
VIDEOPHY_PYTHON selects an already provisioned interpreter without installing into it.
VIDEOPHY_REPO and VIDEOPHY_CKPT select the source and weight directories.
Existing assets are reused unchanged. New downloads need git and network access.
HELP
    exit 0
elif (( $# )); then
    echo "Usage: bash scripts/setup_videophy_judge.sh [--help]" >&2
    exit 2
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
prefix="$(realpath -m "${VIDEOPHY_ENV:-$root/.venv-videophy}")"
repo="$(realpath -m "${VIDEOPHY_REPO:-$root/third_party/videophy}")"
checkpoint="$(realpath -m "${VIDEOPHY_CKPT:-$root/models/videocon_physics}")"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1

if [[ -n "${VIDEOPHY_PYTHON:-}" ]]; then
    python="$(type -P "$VIDEOPHY_PYTHON")" || { echo "Missing VIDEOPHY_PYTHON" >&2; exit 1; }
    [[ "$python" == /* ]] || python="$PWD/$python"
else
    python="$prefix/bin/python"
    if [[ -e "$prefix" && ! -f "$prefix/pyvenv.cfg" ]]; then
        echo "Choose another VIDEOPHY_ENV. $prefix is not a Python venv." >&2
        exit 1
    fi
    portable=("$root"/.python-runtime/cpython-3.11.*/bin/python3.11)
    base=python3.11
    [[ ! -x "${portable[0]}" ]] || base="${portable[0]}"
    base="${VIDEOPHY_BASE_PYTHON:-$base}"
    uv_bin="${UV_BIN:-uv}"
    if command -v "$uv_bin" >/dev/null; then
        [[ -e "$prefix" ]] || "$uv_bin" venv --python "$base" "$prefix"
        installer=("$uv_bin" pip install --python "$python")
    else
        [[ -e "$prefix" ]] || "$base" -m venv "$prefix"
        [[ -x "$prefix/bin/pip" ]] || "$python" -m ensurepip
        installer=("$python" -m pip install)
    fi
    # Native SM100 support. Pin both CUDA builds through the second resolution.
    gpu=(torch==2.8.0+cu128 torchvision==0.23.0+cu128)
    "${installer[@]}" --index-url https://download.pytorch.org/whl/cu128 "${gpu[@]}"
    "${installer[@]}" "${gpu[@]}" 'numpy<2' 'pandas<3' transformers==4.28.1 peft==0.4.0 \
        accelerate==0.25.0 huggingface-hub==0.25.2 'protobuf<4' sentencepiece==0.1.99 \
        einops icecream h5py pillow decord==0.6.0 tqdm
fi

# Stage each new asset on its destination filesystem. An interrupted download
# must not leave a half-populated model directory that later runs would reuse.
"$python" - "$repo" "$checkpoint" <<'PY'
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

repo, checkpoint = map(Path, sys.argv[1:])
for path, required in [(repo, "utils/prepare_data.py"), (checkpoint, "config.json")]:
    if path.exists():
        if not (path / required).is_file():
            sys.exit(f"Refusing to overwrite {path}. Choose a new directory or supply {required}.")
        print(f"Reusing {path}")
        continue
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "asset"
        if path == repo:
            subprocess.run(["git", "clone", "--no-checkout",
                            "https://github.com/Hritikbansal/videophy.git", stage], check=True)
            subprocess.run(["git", "-C", stage, "checkout", "--detach",
                            "01d366c979e4a82875852adbf427ccc036e7373a"], check=True)
        else:
            from huggingface_hub import snapshot_download
            snapshot_download("videophysics/videocon_physics",
                              revision="2b908dfc044350a1441efc785235c0dc110f14e1",
                              local_dir=str(stage))
        stage.rename(path)
PY
printf 'export VIDEOPHY_PYTHON=%q\nexport VIDEOPHY_REPO=%q\nexport VIDEOPHY_CKPT=%q\n' \
    "$python" "$repo" "$checkpoint"
