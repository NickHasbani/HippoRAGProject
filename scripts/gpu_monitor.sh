#!/usr/bin/env bash
# Log GPU temperature, power, clocks, memory and throttle reasons every 2 s.
# Usage: bash scripts/gpu_monitor.sh logs/gpu.csv &
set -euo pipefail
out="${1:-logs/gpu_monitor.csv}"
mkdir -p "$(dirname "$out")"
# line-buffered so a power cut loses little
stdbuf -oL nvidia-smi \
  --query-gpu=timestamp,temperature.gpu,power.draw,power.limit,clocks.sm,utilization.gpu,memory.used,clocks_throttle_reasons.active \
  --format=csv -l 2 >> "$out"
