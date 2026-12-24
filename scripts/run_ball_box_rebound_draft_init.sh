#!/usr/bin/env bash
# Reuse the two existing CPU preview drafts. Keep the dual-reference run intact.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
pilot=outputs/code2video_editing/pilot
exec bash scripts/run_code2video_editing.sh --start-at refine \
    --draft-root "$pilot/cpu_preview/simulation/drafts" \
    --out "$pilot/h3_draft_init" --noise-mode global --seed 42 "$@"
