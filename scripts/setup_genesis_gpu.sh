#!/usr/bin/env bash
# Create a separate Genesis worker. SAM 3D and Genesis require different torch builds.
set -euo pipefail

if [[ "${1:-}" == --help ]]; then
    cat <<'HELP'
bash scripts/setup_genesis_gpu.sh
Install requirements-genesis.txt into GENESIS_ENV (default .venv-genesis).
GENESIS_BASE_PYTHON selects the base interpreter (default local Python 3.11).
GENESIS_TORCH_VERSION and GENESIS_TORCH_BACKEND default to 2.8.0 and cu128.
Set UV_BIN to the path of uv, or use pip if uv is unavailable.
HELP
    exit 0
elif (( $# )); then
    echo "Usage: bash scripts/setup_genesis_gpu.sh [--help]" >&2
    exit 2
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
prefix="$(realpath -m "${GENESIS_ENV:-$root/.venv-genesis}")"
python="$prefix/bin/python"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
if [[ -e "$prefix" && ! -f "$prefix/pyvenv.cfg" ]]; then
    echo "Choose another GENESIS_ENV. $prefix exists and is not a Python venv." >&2
    exit 1
fi

portable=("$root"/.python-runtime/cpython-3.11.*/bin/python3.11)
base=python3.11
[[ ! -x "${portable[0]}" ]] || base="${portable[0]}"
base="${GENESIS_BASE_PYTHON:-$base}"
uv_bin="${UV_BIN:-uv}"
if command -v "$uv_bin" >/dev/null; then
    [[ -x "$python" ]] || "$uv_bin" venv --python "$base" "$prefix"
    installer=("$uv_bin" pip install --python "$python")
else
    [[ -x "$python" ]] || "$base" -m venv "$prefix"
    [[ -x "$prefix/bin/pip" ]] || "$python" -m ensurepip
    installer=("$python" -m pip install)
fi

# cu128 includes SM100 kernels. Keep the exact build when installing Genesis.
backend="${GENESIS_TORCH_BACKEND:-cu128}"
torch="torch==${GENESIS_TORCH_VERSION:-2.8.0}+$backend"
"${installer[@]}" --index-url "https://download.pytorch.org/whl/$backend" "$torch"
"${installer[@]}" "$torch" -r "$root/requirements-genesis.txt"
printf 'export GENESIS_PYTHON=%q\n' "$python"
