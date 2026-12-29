#!/usr/bin/env bash
# Fixed PhyCoVE selection, focused dynamics and exact-sigma H3, followed by scoring.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_phycove_bottom53.sh --workflow focused "$@"
