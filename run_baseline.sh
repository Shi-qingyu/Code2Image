#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ "${1:-}" == "--h3" ]]; then
    shift
    exec bash ./run_baseline_8gpu.sh "$@"
fi

python_bin="${PYTHON:-python3}"
if [[ -z "${PYTHON:-}" && -x .venv/bin/python ]]; then
    python_bin=.venv/bin/python
fi

"$python_bin" -m code2image run examples/bounce.json \
    --out outputs/bounce --modes gray sparse translation mesh hybrid
"$python_bin" -m code2image run examples/roll.json \
    --out outputs/roll --modes gray sparse mesh hybrid --compare-spin basketball
"$python_bin" -m code2image score outputs/roll --out outputs/roll/marker_scores.json
