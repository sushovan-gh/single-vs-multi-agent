#!/usr/bin/env python3
"""Build the v2 before/after CSVs and chart from saved runs. Needs no Ollama.

Run it any time, including while the v2 run is still going: it only compares
topics that already have a judged v2 result.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agent_bench.config import BenchmarkConfig  # noqa: E402
from agent_bench.report_v2 import generate_report  # noqa: E402

if __name__ == "__main__":
    print(generate_report(BenchmarkConfig().results_dir))
