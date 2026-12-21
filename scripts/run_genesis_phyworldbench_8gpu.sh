#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/run_physics_bench_8gpu.sh" phyworldbench "$@"
