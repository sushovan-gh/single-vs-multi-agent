"""Unit tests for LLM-as-judge rubric parsing and metrics aggregation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent_bench.config import BenchmarkConfig
from agent_bench.judge import judge_summary
from agent_bench.llm import LLMResponse
from agent_bench.metrics import JudgeScore, RunResult, aggregate_architecture
from agent_bench.tools import LocalDocumentStore


class FixedJudgeClient:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def chat(self, messages: list[dict[str, Any]], **_: Any) -> LLMResponse:
        return LLMResponse(content=json.dumps(self._payload), eval_count=45)


def test_judge_enforces_additive_rubric_sum(tmp_path: Path) -> None:
    (tmp_path / "f1.txt").write_text("Fact one is 42%.", encoding="utf-8")
    store = LocalDocumentStore(tmp_path)
    run = RunResult(
        topic_id="t1",
        topic_title="Title",
        architecture="single",
        summary="Fact one is 42% [f1.txt].",
        latency_s=10.0,
        total_tokens_generated=100,
        prompt_tokens=200,
        llm_calls=2,
        docs_read=["f1.txt"],
        valid_citations=["f1.txt"],
        invalid_citations=[],
        total_citation_mentions=1,
        word_count=5,
        success=False,
    )
    # Even if model reports inconsistent overall=9, judge recomputes 3.5+2.5+2.0=8.0.
    client = FixedJudgeClient(
        {
            "faithfulness": 3.5,
            "citation_accuracy": 2.5,
            "coverage": 2.0,
            "overall": 9.0,
            "rationale": "Accurate but brief.",
        }
    )
    score = judge_summary(
        run=run,
        topic_prompt="Summarize.",
        key_facts=["Fact one is 42%."],
        store=store,
        client=client,
        config=BenchmarkConfig(),
    )
    assert score.overall == 8.0
    assert score.faithfulness == 3.5


def test_aggregate_architecture() -> None:
    r1 = RunResult(
        topic_id="t1",
        topic_title="T1",
        architecture="single",
        summary="x",
        latency_s=10.0,
        total_tokens_generated=200,
        prompt_tokens=500,
        llm_calls=3,
        docs_read=["a.txt"],
        valid_citations=["a.txt"],
        invalid_citations=[],
        total_citation_mentions=1,
        word_count=100,
        success=True,
        judge=JudgeScore(overall=8.0, faithfulness=3.0, citation_accuracy=2.5, coverage=2.5, rationale="ok"),
    )
    r2 = RunResult(
        topic_id="t2",
        topic_title="T2",
        architecture="single",
        summary="y",
        latency_s=20.0,
        total_tokens_generated=400,
        prompt_tokens=700,
        llm_calls=5,
        docs_read=["a.txt"],
        valid_citations=[],
        invalid_citations=[],
        total_citation_mentions=0,
        word_count=50,
        success=False,
        judge=JudgeScore(overall=4.0, faithfulness=2.0, citation_accuracy=1.0, coverage=1.0, rationale="weak"),
    )
    agg = aggregate_architecture([r1, r2])
    assert agg["avg_quality"] == 6.0
    assert agg["avg_latency_s"] == 15.0
    assert agg["avg_tokens"] == 300.0
    assert agg["avg_llm_calls"] == 4.0
    assert agg["success_rate_pct"] == 50.0
