"""Central configuration for local Ollama inference and benchmark thresholds.

Keeping model parameters, context caps, and success thresholds in one typed
config guarantees that Version A (single agent) and Version B (multi-agent)
run under identical inference settings so latency and token comparisons stay
fair.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BenchmarkConfig:
    """Immutable runtime settings shared across both agent architectures."""

    ollama_base_url: str = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    model: str = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b-instruct")
    judge_model: str = os.environ.get("OLLAMA_JUDGE_MODEL", "qwen2.5:7b-instruct")

    # 6144 tokens comfortably fits 5 local source files (~350-500 words each)
    # plus system instructions without silently truncating context on CPU.
    num_ctx: int = 6144
    temperature: float = 0.2
    judge_temperature: float = 0.0

    # Generous timeout because 7B inference on CPU-only hardware can take
    # 60-180s for long prompts or revisions.
    request_timeout_s: float = 600.0

    # Generation caps prevent runaway loops on CPU while giving enough budget
    # for thorough, cited research summaries.
    single_step_num_predict: int = 640
    planner_num_predict: int = 256
    researcher_num_predict: int = 640
    writer_num_predict: int = 768
    critic_num_predict: int = 280
    judge_num_predict: int = 320

    # Single-agent ReAct loop budget and multi-agent Critic revision budget.
    single_max_steps: int = 8
    multi_max_revisions: int = 1

    # Success criteria: a summary must be substantive and cite at least 3
    # distinct real source files (out of 5) with no fabricated filenames.
    min_summary_words: int = 80
    min_distinct_valid_citations: int = 3

    repo_root: Path = Path(__file__).resolve().parents[2]

    @property
    def data_dir(self) -> Path:
        return self.repo_root / "data"

    @property
    def topics_file(self) -> Path:
        return self.data_dir / "topics.json"

    @property
    def results_dir(self) -> Path:
        return self.repo_root / "results"
