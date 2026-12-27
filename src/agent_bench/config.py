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

    # 4096 tokens fits all 5 local source files (~300 words each, ~2000 tokens)
    # plus prompts and outputs while keeping CPU KV-cache and prefill fast.
    num_ctx: int = 4096
    temperature: float = 0.2
    judge_temperature: float = 0.0

    # Generous timeout because 7B inference on CPU-only hardware can take
    # 60-240s for multi-document prompts.
    request_timeout_s: float = 600.0

    # Generation caps tuned for CPU-only 7B inference: concise enough to finish
    # 15 topics cleanly while giving ample room for 180-260 word cited summaries.
    single_step_num_predict: int = 768
    planner_num_predict: int = 160
    researcher_num_predict: int = 512
    writer_num_predict: int = 550
    critic_num_predict: int = 160
    judge_num_predict: int = 180

    # Single-agent ReAct loop budget and multi-agent Critic revision budget.
    single_max_steps: int = 9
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
