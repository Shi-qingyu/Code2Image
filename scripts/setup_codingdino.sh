#!/usr/bin/env bash
# Install the browser runtime separately from the project Python and GPU stack.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root="$(pwd)"
web="${CODINGDINO_RUNTIME:-$root/.codingdino-web}"
mkdir -p "$web"
web="$(cd "$web" && pwd)"
export PLAYWRIGHT_BROWSERS_PATH="$web/browsers"

# Some GPU images provide neither node nor npm. Install the official Linux
# distribution as one unit, without modifying /usr or the user's shell.
install_portable_node() (
    case "$(uname -m)" in
        x86_64) arch=x64 ;;
        aarch64|arm64) arch=arm64 ;;
        *) echo "Unsupported Node.js architecture. Set NODE_BIN and NPM_BIN." >&2; exit 1 ;;
    esac
    base="${NODE_DIST_BASE:-https://nodejs.org/dist}"
    temp="$(mktemp -d "$web/.node-install.XXXXXXXX")"
    trap 'rm -rf -- "$temp"' EXIT
    cd "$temp"
    echo "Installing project-local Node.js and npm under $web/node"
    curl -fsSL --retry 3 --connect-timeout 20 "${base%/}/latest-v22.x/SHASUMS256.txt" -o sums
    awk -v arch="$arch" '$2 ~ ("^node-v22[.][0-9]+[.][0-9]+-linux-" arch "[.]tar[.]gz$") {print $1 "  " $2; exit}' sums > checksum
    if [[ ! -s checksum ]]; then
        echo "No Linux $arch Node.js archive in $base/latest-v22.x/SHASUMS256.txt" >&2
        exit 1
    fi
    read -r _ archive < checksum
    version="${archive#node-}"
    curl -fsSL --retry 3 --connect-timeout 20 "${base%/}/${version%%-linux-*}/$archive" -o "$archive"
    sha256sum -c checksum
    tar -xzf "$archive" --no-same-owner
    mv -T "${archive%.tar.gz}" "$web/node"
)

export PATH="$web/node/bin:$PATH"
node="${NODE_BIN:-node}"
npm="${NPM_BIN:-npm}"
if ! "$node" -e 'process.exit(Number(process.versions.node.split(".")[0]) < 20 ? 1 : 0)' 2>/dev/null ||
   ! "$npm" --version >/dev/null 2>&1; then
    if [[ -n "${NODE_BIN:-}" || -n "${NPM_BIN:-}" ]]; then
        echo "Set NODE_BIN and NPM_BIN to a working Node.js 20+ pair, or unset both for automatic setup." >&2
        exit 1
    fi
    install_portable_node
    hash -r
fi
node="$(command -v "$node")"
export PATH="$(dirname "$node"):$PATH"
echo "Using $node and $(command -v "$npm")"
"$npm" install --prefix "$web" --no-audit --no-fund playwright@1.56.1 three@0.169.0
"$node" "$web/node_modules/playwright/cli.js" install chromium

if [[ "${1:-}" == --web-only || -n "${VLLM_BIN:-}" ]]; then
    exit 0
fi
env_dir="$root/.venv-codingdino"
uv="${UV_BIN:-uv}"
if ! command -v "$uv" >/dev/null && command -v "${CODINGDINO_PYTHON:-python3.13}" >/dev/null; then
    [[ -x "$env_dir/bin/python" ]] || "${CODINGDINO_PYTHON:-python3.13}" -m venv "$env_dir"
    "$env_dir/bin/python" -m pip install 'vllm==0.29.0' huggingface_hub
else
    if ! command -v "$uv" >/dev/null; then
        uv="$web/bootstrap/bin/uv"
        if [[ ! -x "$uv" ]]; then
            echo "Installing project-local uv to provision Python 3.13"
            "${PYTHON:-.venv/bin/python}" -m pip install --target "$web/bootstrap" --no-deps uv
        fi
    fi
    export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$root/.python-runtime}"
    [[ -x "$env_dir/bin/python" ]] || "$uv" venv --python "${CODINGDINO_PYTHON:-3.13}" "$env_dir"
    "$uv" pip install --python "$env_dir/bin/python" 'vllm==0.29.0' huggingface_hub
fi
