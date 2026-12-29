# Shared by the installer and launcher. The GPU pod can mount the user's
# Miniconda tree without sourcing that user's shell initialization.
physcoder_project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
physcoder_venv="$physcoder_project/.venv-physcoder"
physcoder_conda=""
for candidate in "${CONDA_EXE:-}" "$(type -P conda || true)" \
    "$physcoder_project/../../../miniconda3/bin/conda" \
    "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" /opt/conda/bin/conda; do
    if [[ -f "$candidate" && -x "$candidate" ]]; then
        physcoder_conda="$(realpath "$candidate")"
        export CONDA_EXE="$physcoder_conda"
        export PATH="${physcoder_conda%/*}:$PATH"
        break
    fi
done
unset candidate

if [[ -z "${PHYSCODER_PYTHON:-}" && -x "$physcoder_venv/bin/python" &&
      ( -z "$physcoder_conda" || "${PHYSCODER_USE_VENV:-0}" == 1 ) ]]; then
    export PHYSCODER_PYTHON="$physcoder_venv/bin/python"
fi
