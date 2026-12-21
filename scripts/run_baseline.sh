#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ "${1:-}" == "--h3" ]]; then
    shift
    exec bash ./scripts/run_baseline_8gpu.sh "$@"
fi

source ./scripts/runtime.sh

"$python_bin" -m code2image run examples/bounce.json \
    --out outputs/bounce --modes gray sparse translation mesh hybrid
"$python_bin" -m code2image run examples/roll.json \
    --out outputs/roll --modes gray sparse mesh hybrid --compare-spin basketball
"$python_bin" -m code2image score outputs/roll --out outputs/roll/marker_scores.json
