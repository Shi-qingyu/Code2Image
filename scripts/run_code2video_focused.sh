#!/usr/bin/env bash
# Run local object dynamics, source compositing, and exact-sigma H3 refinement.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_code2video_editing.sh --workflow focused "$@"
