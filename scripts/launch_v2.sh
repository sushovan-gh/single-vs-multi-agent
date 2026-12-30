#!/usr/bin/env bash
# Start scripts/run_v2.sh in the background with nohup, logging to
# results/logs/v2_benchmark.log, and print the launcher PID.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/logs
nohup scripts/run_v2.sh "$@" >> results/logs/v2_benchmark.log 2>&1 &
echo "v2 launcher PID: $!"
echo "log: results/logs/v2_benchmark.log"
