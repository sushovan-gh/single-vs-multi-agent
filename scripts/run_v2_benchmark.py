#!/usr/bin/env python3
"""CLI entry point for the resumable v2 multi-agent run (see agent_bench.benchmark_v2)."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agent_bench.benchmark_v2 import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
