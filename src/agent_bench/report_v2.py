"""Before/after report: v1 single vs v1 multi vs v2 multi on the same topics.

Why compare only on topics that have a v2 run?
v2 runs on a subset of the 15 topics. Averaging v1 over all 15 and v2 over 6
would mix topic difficulty into the comparison, so every arm is restricted to
exactly the topics that have a judged v2 run. This also makes the report valid
while the v2 run is still in progress.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from agent_bench.metrics import RunResult, aggregate_architecture  # noqa: E402

ARMS: tuple[tuple[str, str], ...] = (
    ("single", "v1 single"),
    ("multi", "v1 multi"),
    ("multi_v2", "v2 multi"),
)
ARM_COLORS = {"single": "#2563eb", "multi": "#dc2626", "multi_v2": "#16a34a"}
V1_TIMEOUT_S = 600.0


@dataclass(frozen=True)
class CallDiagnostics:
    """Per-run facts that explain *why* a multi-agent run passed or failed."""

    topic_id: str
    architecture: str
    planner_done_reason: str
    planner_tokens: int
    researcher_calls: int
    researcher_truncated: int
    max_call_latency_s: float
    calls_over_600s: int
    critic_verdicts: str
    error: str


def load_runs(runs_dir: Path) -> list[RunResult]:
    """Load every saved RunResult JSON in a folder (missing folder -> empty)."""
    if not runs_dir.exists():
        return []
    return [
        RunResult.from_dict(json.loads(p.read_text(encoding="utf-8")))
        for p in sorted(runs_dir.glob("*.json"))
    ]


def select_comparison(v1_runs: list[RunResult], v2_runs: list[RunResult]) -> tuple[list[str], dict[str, list[RunResult]]]:
    """Restrict all three arms to the topics that have a judged v2 run."""
    topics = sorted({r.topic_id for r in v2_runs if r.judge is not None})
    by_arch: dict[str, list[RunResult]] = {}
    for arch, _ in ARMS:
        pool = v2_runs if arch == "multi_v2" else v1_runs
        by_arch[arch] = sorted(
            (r for r in pool if r.architecture == arch and r.topic_id in topics),
            key=lambda r: r.topic_id,
        )
    return topics, by_arch


def summary_rows(by_arch: dict[str, list[RunResult]]) -> list[dict[str, object]]:
    """One row per arm with the same 5 headline metrics as the v1 README."""
    rows: list[dict[str, object]] = []
    for arch, label in ARMS:
        agg = aggregate_architecture(by_arch.get(arch, []))
        if not agg:
            continue
        rows.append(
            {
                "arm": label,
                "architecture": arch,
                "n_topics": agg["n_topics"],
                "avg_quality": agg["avg_quality"],
                "avg_latency_s": agg["avg_latency_s"],
                "avg_tokens": agg["avg_tokens"],
                "avg_llm_calls": agg["avg_llm_calls"],
                "success_rate_pct": agg["success_rate_pct"],
            }
        )
    return rows


def diagnose(run: RunResult) -> CallDiagnostics:
    """Extract planner truncation, per-call latency and timeout facts from a trace."""
    nodes = [t for t in run.trace if "node" in t]
    planner = next((t for t in nodes if t["node"] == "planner"), {})
    researchers = [t for t in nodes if str(t["node"]).startswith("researcher")]
    latencies = [float(t["latency_s"]) for t in nodes if "latency_s" in t]
    verdicts = [str(t.get("verdict", "")) for t in nodes if t["node"] == "critic"]
    return CallDiagnostics(
        topic_id=run.topic_id,
        architecture=run.architecture,
        planner_done_reason=str(planner.get("done_reason", "")),
        planner_tokens=int(planner.get("eval_count", 0) or 0),
        researcher_calls=sum(1 for t in researchers if "latency_s" in t),
        researcher_truncated=sum(1 for t in researchers if t.get("done_reason") == "length"),
        max_call_latency_s=round(max(latencies), 1) if latencies else 0.0,
        calls_over_600s=sum(1 for x in latencies if x > V1_TIMEOUT_S),
        critic_verdicts="/".join(verdicts),
        error=run.error or "",
    )


def markdown_table(rows: list[dict[str, object]]) -> str:
    """Render the summary rows as the README before/after table."""
    lines = [
        "| Arm | Topics | Quality (1-10) | Latency (s) | Tokens generated | LLM calls | Success |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['arm']} | {r['n_topics']} | {r['avg_quality']} | {r['avg_latency_s']} | "
            f"{r['avg_tokens']} | {r['avg_llm_calls']} | {r['success_rate_pct']}% |"
        )
    return "\n".join(lines)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def per_topic_rows(by_arch: dict[str, list[RunResult]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for arch, label in ARMS:
        for r in by_arch.get(arch, []):
            d = diagnose(r)
            rows.append(
                {
                    "topic_id": r.topic_id,
                    "arm": label,
                    "quality_score": r.judge.overall if r.judge else "",
                    "latency_s": r.latency_s,
                    "total_tokens_generated": r.total_tokens_generated,
                    "llm_calls": r.llm_calls,
                    "success": r.success,
                    "valid_citations_count": len(r.valid_citations),
                    "word_count": r.word_count,
                    "planner_done_reason": d.planner_done_reason,
                    "researcher_calls": d.researcher_calls,
                    "researcher_truncated": d.researcher_truncated,
                    "max_call_latency_s": d.max_call_latency_s,
                    "calls_over_600s": d.calls_over_600s,
                    "critic_verdicts": d.critic_verdicts,
                    "failure_reasons": "; ".join(r.failure_reasons),
                }
            )
    return rows


def plot_before_after(topics: list[str], by_arch: dict[str, list[RunResult]], rows: list[dict[str, object]], out: Path) -> Path:
    """Five headline metrics as bars plus per-topic quality, one colour per arm."""
    metrics = [
        ("avg_quality", "Quality (1-10)"),
        ("avg_latency_s", "Latency (s)"),
        ("avg_tokens", "Tokens generated"),
        ("avg_llm_calls", "LLM calls"),
        ("success_rate_pct", "Success rate (%)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (key, title) in zip(axes.flat, metrics, strict=False):
        labels = [str(r["arm"]) for r in rows]
        values = [float(r[key] or 0) for r in rows]  # type: ignore[arg-type]
        colors = [ARM_COLORS[str(r["architecture"])] for r in rows]
        bars = ax.bar(labels, values, color=colors)
        ax.bar_label(bars, fmt="%.1f", fontsize=9)
        ax.set_title(title)
        ax.margins(y=0.15)
    ax = axes.flat[5]
    width = 0.27
    for i, (arch, label) in enumerate(ARMS):
        scores = {r.topic_id: (r.judge.overall if r.judge else 0.0) for r in by_arch.get(arch, [])}
        xs = [j + (i - 1) * width for j in range(len(topics))]
        ax.bar(xs, [scores.get(t, 0.0) for t in topics], width, label=label, color=ARM_COLORS[arch])
    ax.set_xticks(range(len(topics)))
    ax.set_xticklabels([t.replace("topic_", "t") for t in topics])
    ax.set_ylim(0, 11)
    ax.set_title("Quality per topic")
    ax.legend(fontsize=8, loc="lower right")
    fig.suptitle(
        f"v2 per-file Researcher: before/after on the same {len(topics)} topics "
        "(qwen2.5:7b-instruct, CPU only)"
    )
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def generate_report(results_dir: Path) -> str:
    """Write the v2 CSVs and chart into `results_dir` and return the markdown table."""
    v1_runs = load_runs(results_dir / "runs")
    v2_runs = load_runs(results_dir / "runs_v2")
    topics, by_arch = select_comparison(v1_runs, v2_runs)
    if not topics:
        return "No judged v2 runs yet."
    rows = summary_rows(by_arch)
    _write_csv(results_dir / "v2_before_after.csv", rows)
    _write_csv(results_dir / "v2_per_topic.csv", per_topic_rows(by_arch))
    plot_before_after(topics, by_arch, rows, results_dir / "v2_before_after.png")
    return f"Topics: {', '.join(topics)}\n\n" + markdown_table(rows)
