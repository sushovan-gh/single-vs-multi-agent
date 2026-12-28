"""Matplotlib chart generation for benchmark results.

Generates publication-clean PNG charts directly from real RunResult data:
1. quality_vs_latency.png — Required Quality vs Latency scatter plot (with mean crosshairs)
2. metrics_comparison.png — Normalized side-by-side comparison of all 5 headline metrics
3. per_topic_quality.png  — Per-topic quality comparison across all 15 topics
"""

from __future__ import annotations

from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from agent_bench.metrics import RunResult, aggregate_architecture  # noqa: E402

SINGLE_COLOR = "#2563eb"
MULTI_COLOR = "#dc2626"


def generate_charts(results: list[RunResult], output_dir: Path) -> list[Path]:
    """Generate all PNG benchmark charts and return their file paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    singles = sorted([r for r in results if r.architecture == "single"], key=lambda r: r.topic_id)
    multis = sorted([r for r in results if r.architecture == "multi"], key=lambda r: r.topic_id)

    created: list[Path] = []
    if singles or multis:
        created.append(_plot_quality_vs_latency(singles, multis, output_dir / "quality_vs_latency.png"))
        created.append(_plot_metrics_comparison(singles, multis, output_dir / "metrics_comparison.png"))
        created.append(_plot_per_topic_quality(singles, multis, output_dir / "per_topic_quality.png"))
    return created


def _plot_quality_vs_latency(
    singles: list[RunResult],
    multis: list[RunResult],
    out_path: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=160)

    def _scatter(runs: list[RunResult], color: str, label: str, marker: str) -> None:
        ok_x = [r.latency_s for r in runs if r.success and r.judge is not None]
        ok_y = [r.judge.overall for r in runs if r.success and r.judge is not None]
        fail_x = [r.latency_s for r in runs if not r.success and r.judge is not None]
        fail_y = [r.judge.overall for r in runs if not r.success and r.judge is not None]

        if ok_x:
            ax.scatter(ok_x, ok_y, c=color, marker=marker, s=75, alpha=0.85, label=f"{label} (pass)", edgecolors="white", linewidths=0.7)
        if fail_x:
            ax.scatter(fail_x, fail_y, facecolors="none", edgecolors=color, marker=marker, s=85, linewidths=1.8, label=f"{label} (fail)")

        all_x = ok_x + fail_x
        all_y = ok_y + fail_y
        if all_x:
            mx, my = mean(all_x), mean(all_y)
            ax.scatter([mx], [my], c=color, marker="*", s=240, edgecolors="black", linewidths=0.8, zorder=5)
            ax.annotate(
                f"{label} mean\n({mx:.0f}s, {my:.2f}/10)",
                xy=(mx, my),
                xytext=(10, -18 if label == "Single" else 12),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color=color,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, alpha=0.85),
            )

    _scatter(singles, SINGLE_COLOR, "Single", "o")
    _scatter(multis, MULTI_COLOR, "Multi", "s")

    ax.set_title("Quality Score vs Latency — Single ReAct vs LangGraph Multi-Agent (CPU)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("End-to-End Latency per Topic (seconds, CPU-only)", fontsize=10)
    ax.set_ylabel("LLM-as-Judge Quality Score (1–10)", fontsize=10)
    ax.set_ylim(0.5, 10.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_metrics_comparison(
    singles: list[RunResult],
    multis: list[RunResult],
    out_path: Path,
) -> Path:
    s_agg = aggregate_architecture(singles)
    m_agg = aggregate_architecture(multis)

    panels = [
        ("Quality (1–10)", s_agg.get("avg_quality") or 0, m_agg.get("avg_quality") or 0, "{:.2f}"),
        ("Avg Latency (s)", s_agg.get("avg_latency_s") or 0, m_agg.get("avg_latency_s") or 0, "{:.1f}s"),
        ("Avg Tokens Gen", s_agg.get("avg_tokens") or 0, m_agg.get("avg_tokens") or 0, "{:.0f}"),
        ("Avg LLM Calls", s_agg.get("avg_llm_calls") or 0, m_agg.get("avg_llm_calls") or 0, "{:.2f}"),
        ("Success Rate (%)", s_agg.get("success_rate_pct") or 0, m_agg.get("success_rate_pct") or 0, "{:.1f}%"),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(14, 3.8), dpi=160)
    for ax, (title, sv, mv, fmt) in zip(axes, panels, strict=True):
        bars = ax.bar(["Single", "Multi"], [sv, mv], color=[SINGLE_COLOR, MULTI_COLOR], width=0.55)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        top = max(sv, mv, 1.0) * 1.22
        ax.set_ylim(0, top)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for bar, val in zip(bars, [sv, mv], strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + top * 0.03,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    fig.suptitle("Headline Benchmark Metrics — Single Agent vs Multi-Agent (15 Topics, CPU)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_per_topic_quality(
    singles: list[RunResult],
    multis: list[RunResult],
    out_path: Path,
) -> Path:
    single_map = {r.topic_id: (r.judge.overall if r.judge else 0.0) for r in singles}
    multi_map = {r.topic_id: (r.judge.overall if r.judge else 0.0) for r in multis}
    topic_ids = sorted(set(single_map) | set(multi_map))

    x = list(range(len(topic_ids)))
    width = 0.38
    s_vals = [single_map.get(tid, 0.0) for tid in topic_ids]
    m_vals = [multi_map.get(tid, 0.0) for tid in topic_ids]

    fig, ax = plt.subplots(figsize=(12, 4.5), dpi=160)
    ax.bar([i - width / 2 for i in x], s_vals, width=width, color=SINGLE_COLOR, label="Single Agent (ReAct)")
    ax.bar([i + width / 2 for i in x], m_vals, width=width, color=MULTI_COLOR, label="Multi-Agent (LangGraph)")

    ax.set_xticks(x)
    ax.set_xticklabels(topic_ids, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylim(0, 10.8)
    ax.set_ylabel("Quality Score (1–10)", fontsize=10)
    ax.set_title("Per-Topic Quality Score Across All 15 Topics", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
