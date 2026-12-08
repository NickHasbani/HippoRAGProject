#!/usr/bin/env bash
# Run a command with gpu_monitor.sh in the background.
# Usage: bash scripts/run_with_gpu_monitor.sh logs/gpu_<name>.csv <command> [args...]
set -uo pipefail
csv="$1"; shift
bash scripts/gpu_monitor.sh "$csv" &
mon=$!
trap 'kill $mon 2>/dev/null; pkill -P $mon 2>/dev/null' EXIT
"$@"
status=$?
echo "command exit code: $status"
exit $status
