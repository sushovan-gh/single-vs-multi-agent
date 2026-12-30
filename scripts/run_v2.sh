#!/usr/bin/env bash
# Run the v2 subset one topic at a time, then build the report.
#
# Why one topic per process: each topic takes the benchmark lock only while it
# runs, so other CPU benchmarks on the same machine can't overlap with a timed
# run. With --resume, re-running this script skips finished topics, so it is
# also the restart command after a crash or reboot.
#
# Usage (background):  scripts/launch_v2.sh
# Usage (foreground):  scripts/run_v2.sh [topic_ids_comma_separated]
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-.venv/bin/python}"
LOCK_FILE="${BENCH_LOCK_FILE:-/tmp/single-vs-multi-agent-bench.lock}"
TOPICS="${1:-topic_02,topic_03,topic_04,topic_06,topic_11,topic_15}"

IFS=',' read -ra TOPIC_LIST <<< "$TOPICS"
for topic in "${TOPIC_LIST[@]}"; do
  echo "=== [$(date '+%Y-%m-%d %H:%M:%S %Z')] Waiting for lock: ${topic} ==="
  flock "$LOCK_FILE" "$PY" -u scripts/run_v2_benchmark.py --resume --topics "$topic"
  echo "=== [$(date '+%Y-%m-%d %H:%M:%S %Z')] Finished ${topic} ==="
done

"$PY" -u scripts/make_v2_report.py
echo "=== [$(date '+%Y-%m-%d %H:%M:%S %Z')] ALL V2 RUNS COMPLETE ==="
