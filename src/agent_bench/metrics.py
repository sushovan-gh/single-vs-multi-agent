"""Typed run results, deterministic success checks, and summary aggregation.

Separating deterministic success validation (non-empty substantive summary,
minimum distinct real citations, zero fabricated filenames) from the LLM-as-judge
quality score makes failure analysis transparent and reproducible.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from statistics import mean, median
from typing import Any

from agent_bench.citations import CitationReport, extract_citations


@dataclass
class JudgeScore:
    """Structured 1-10 rubric result from the local LLM judge."""

    overall: float
    faithfulness: float
    citation_accuracy: float
    coverage: float
    rationale: str
    raw_output: str = ""


@dataclass
class RunResult:
    """Complete record of one agent architecture running on one topic."""

    topic_id: str
    topic_title: str
    architecture: str  # "single" or "multi"
    summary: str
    latency_s: float
    total_tokens_generated: int
    prompt_tokens: int
    llm_calls: int
    docs_read: list[str]
    valid_citations: list[str]
    invalid_citations: list[str]
    total_citation_mentions: int
    word_count: int
    success: bool
    failure_reasons: list[str] = field(default_factory=list)
    used_write_summary_tool: bool = False
    revisions: int = 0
    error: str | None = None
    judge: JudgeScore | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunResult:
        judge_data = data.get("judge")
        judge = JudgeScore(**judge_data) if isinstance(judge_data, dict) else None
        payload = dict(data)
        payload["judge"] = judge
        return cls(**payload)


def evaluate_success(
    summary: str,
    available_files: list[str],
    *,
    min_words: int = 80,
    min_distinct_valid_citations: int = 3,
    error: str | None = None,
) -> tuple[bool, list[str], CitationReport, int]:
    """Check deterministic success criteria for a produced research summary."""
    report = extract_citations(summary, available_files)
    words = len(summary.split())
    reasons: list[str] = []

    if error:
        reasons.append(f"runtime_error: {error}")
    if words < min_words:
        reasons.append(f"too_short ({words} words < {min_words})")
    if report.distinct_valid_count < min_distinct_valid_citations:
        reasons.append(
            f"insufficient_valid_citations ({report.distinct_valid_count} < {min_distinct_valid_citations})"
        )
    if report.has_invalid_citations:
        reasons.append(
            f"fabricated_citations ({', '.join(report.invalid_cited_files)})"
        )

    return (len(reasons) == 0), reasons, report, words


def aggregate_architecture(results: list[RunResult]) -> dict[str, Any]:
    """Compute headline benchmark metrics for one architecture."""
    if not results:
        return {}

    judged = [r.judge.overall for r in results if r.judge is not None]
    latencies = [r.latency_s for r in results]
    tokens = [r.total_tokens_generated for r in results]
    calls = [r.llm_calls for r in results]
    successes = [1 if r.success else 0 for r in results]

    return {
        "n_topics": len(results),
        "avg_quality": round(mean(judged), 2) if judged else None,
        "median_quality": round(median(judged), 2) if judged else None,
        "avg_latency_s": round(mean(latencies), 2),
        "median_latency_s": round(median(latencies), 2),
        "avg_tokens": round(mean(tokens), 1),
        "total_tokens": sum(tokens),
        "avg_llm_calls": round(mean(calls), 2),
        "success_rate_pct": round(100.0 * sum(successes) / len(results), 1),
        "success_count": sum(successes),
    }
