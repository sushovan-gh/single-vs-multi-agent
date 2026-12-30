"""Tests for the v2 before/after report (no Ollama, uses synthetic RunResults)."""

from __future__ import annotations

import json
from pathlib import Path

from agent_bench.metrics import JudgeScore, RunResult
from agent_bench.report_v2 import diagnose, generate_report, select_comparison, summary_rows


def _run(topic: str, arch: str, quality: float, latency: float, success: bool, trace: list | None = None) -> RunResult:
    return RunResult(
        topic_id=topic, topic_title=topic, architecture=arch, summary="s", latency_s=latency,
        total_tokens_generated=100, prompt_tokens=10, llm_calls=4, docs_read=[], valid_citations=[],
        invalid_citations=[], total_citation_mentions=0, word_count=1, success=success,
        judge=JudgeScore(overall=quality, faithfulness=0, citation_accuracy=0, coverage=0, rationale=""),
        trace=trace or [],
    )


def test_comparison_uses_only_topics_with_v2_runs() -> None:
    v1 = [_run("t1", "single", 10, 100, True), _run("t1", "multi", 1, 900, False), _run("t2", "single", 2, 50, False)]
    v2 = [_run("t1", "multi_v2", 8, 700, True)]
    topics, by_arch = select_comparison(v1, v2)
    assert topics == ["t1"]
    rows = {r["arm"]: r for r in summary_rows(by_arch)}
    assert rows["v1 single"]["avg_quality"] == 10
    assert rows["v1 multi"]["success_rate_pct"] == 0.0
    assert rows["v2 multi"]["avg_latency_s"] == 700


def test_diagnose_counts_truncation_and_slow_calls() -> None:
    trace = [
        {"tool": "read_doc"},
        {"node": "planner", "done_reason": "length", "eval_count": 160, "latency_s": 130.0},
        {"node": "researcher_file", "done_reason": "length", "latency_s": 220.0},
        {"node": "researcher_file", "done_reason": "stop", "latency_s": 120.0},
        {"node": "researcher_file", "file": "x.txt", "error": "ReadTimeout"},
        {"node": "writer", "done_reason": "length", "latency_s": 610.0},
        {"node": "critic", "verdict": "APPROVED", "latency_s": 40.0},
    ]
    d = diagnose(_run("t1", "multi_v2", 8, 1200, True, trace))
    assert d.planner_done_reason == "length"
    assert d.researcher_calls == 2
    assert d.researcher_truncated == 1
    assert d.calls_over_600s == 1
    assert d.max_call_latency_s == 610.0
    assert d.critic_verdicts == "APPROVED"


def test_generate_report_writes_csv_and_chart(tmp_path: Path) -> None:
    for sub, run in (("runs", _run("t1", "single", 9, 100, True)), ("runs", _run("t1", "multi", 1, 900, False)), ("runs_v2", _run("t1", "multi_v2", 8, 700, True))):
        (tmp_path / sub).mkdir(exist_ok=True)
        (tmp_path / sub / f"{run.topic_id}_{run.architecture}.json").write_text(json.dumps(run.to_dict()), encoding="utf-8")
    table = generate_report(tmp_path)
    assert "| v2 multi | 1 | 8 |" in table
    assert (tmp_path / "v2_before_after.csv").exists()
    assert (tmp_path / "v2_per_topic.csv").exists()
    assert (tmp_path / "v2_before_after.png").stat().st_size > 0


def test_generate_report_without_v2_runs(tmp_path: Path) -> None:
    assert generate_report(tmp_path) == "No judged v2 runs yet."
