"""Resumable benchmark runner for Single Agent (ReAct) vs Multi-Agent (LangGraph).

Why incremental per-run JSON persistence + `--resume`?
Running 30 agent executions + 30 judge calls with a 7B model on CPU takes
multiple hours. Saving each topic/architecture run immediately to
`results/runs/<topic_id>_<arch>.json` ensures zero wasted work if a run is
interrupted and lets us inspect exact prompts, tool traces, and failures.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

from agent_bench.agents.multi_agent import run_multi_agent
from agent_bench.agents.single_agent import run_single_agent
from agent_bench.charts import generate_charts
from agent_bench.config import BenchmarkConfig
from agent_bench.judge import judge_summary
from agent_bench.llm import OllamaClient
from agent_bench.metrics import RunResult, aggregate_architecture
from agent_bench.tools import LocalDocumentStore


def load_topics(topics_file: Path) -> list[dict[str, Any]]:
    data = json.loads(topics_file.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected list in {topics_file}")
    return data


def _run_path(runs_dir: Path, topic_id: str, arch: str) -> Path:
    return runs_dir / f"{topic_id}_{arch}.json"


def _save_run(runs_dir: Path, run: RunResult) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = _run_path(runs_dir, run.topic_id, run.architecture)
    path.write_text(json.dumps(run.to_dict(), indent=2), encoding="utf-8")
    return path


def _load_existing_runs(runs_dir: Path) -> list[RunResult]:
    results: list[RunResult] = []
    if not runs_dir.exists():
        return results
    for path in sorted(runs_dir.glob("*.json")):
        results.append(RunResult.from_dict(json.loads(path.read_text(encoding="utf-8"))))
    return results


def write_csv(results: list[RunResult], csv_path: Path) -> None:
    """Write per-run benchmark metrics to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "topic_id",
        "topic_title",
        "architecture",
        "quality_score",
        "faithfulness",
        "citation_accuracy",
        "coverage",
        "latency_s",
        "total_tokens_generated",
        "prompt_tokens",
        "llm_calls",
        "docs_read_count",
        "valid_citations_count",
        "invalid_citations_count",
        "word_count",
        "revisions",
        "success",
        "failure_reasons",
    ]
    ordered = sorted(results, key=lambda r: (r.topic_id, r.architecture))
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in ordered:
            writer.writerow(
                {
                    "topic_id": r.topic_id,
                    "topic_title": r.topic_title,
                    "architecture": r.architecture,
                    "quality_score": r.judge.overall if r.judge else "",
                    "faithfulness": r.judge.faithfulness if r.judge else "",
                    "citation_accuracy": r.judge.citation_accuracy if r.judge else "",
                    "coverage": r.judge.coverage if r.judge else "",
                    "latency_s": r.latency_s,
                    "total_tokens_generated": r.total_tokens_generated,
                    "prompt_tokens": r.prompt_tokens,
                    "llm_calls": r.llm_calls,
                    "docs_read_count": len(r.docs_read),
                    "valid_citations_count": len(r.valid_citations),
                    "invalid_citations_count": len(r.invalid_citations),
                    "word_count": r.word_count,
                    "revisions": r.revisions,
                    "success": r.success,
                    "failure_reasons": "; ".join(r.failure_reasons),
                }
            )


def print_summary_table(results: list[RunResult]) -> None:
    singles = [r for r in results if r.architecture == "single"]
    multis = [r for r in results if r.architecture == "multi"]
    s = aggregate_architecture(singles)
    m = aggregate_architecture(multis)

    print("\n=== BENCHMARK SUMMARY ===", flush=True)
    print(f"{'Metric':<26} | {'Single Agent':>14} | {'Multi-Agent':>14}", flush=True)
    print("-" * 60, flush=True)
    rows = [
        ("Topics completed", str(s.get("n_topics", 0)), str(m.get("n_topics", 0))),
        ("Quality Score (1-10)", str(s.get("avg_quality", "-")), str(m.get("avg_quality", "-"))),
        ("Avg Latency (s)", str(s.get("avg_latency_s", "-")), str(m.get("avg_latency_s", "-"))),
        ("Avg Tokens Generated", str(s.get("avg_tokens", "-")), str(m.get("avg_tokens", "-"))),
        ("Avg # LLM Calls", str(s.get("avg_llm_calls", "-")), str(m.get("avg_llm_calls", "-"))),
        ("Success Rate (%)", f"{s.get('success_rate_pct', '-')}%", f"{m.get('success_rate_pct', '-')}%"),
    ]
    for label, sv, mv in rows:
        print(f"{label:<26} | {sv:>14} | {mv:>14}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Single vs Multi-Agent local research synthesis.")
    parser.add_argument("--resume", action="store_true", help="Skip already-completed topic/architecture runs in results/runs/.")
    parser.add_argument("--topics", type=str, default="", help="Comma-separated topic IDs to run (default: all 15).")
    parser.add_argument(
        "--only",
        choices=["all", "single", "multi", "judge", "charts"],
        default="all",
        help="Run a subset of stages.",
    )
    parser.add_argument("--model", type=str, default="", help="Override Ollama model name.")
    args = parser.parse_args(argv)

    config = BenchmarkConfig()
    if args.model:
        config = BenchmarkConfig(model=args.model, judge_model=args.model)

    runs_dir = config.results_dir / "runs"
    csv_path = config.results_dir / "benchmark.csv"
    topics = load_topics(config.topics_file)

    if args.topics:
        selected = {t.strip() for t in args.topics.split(",") if t.strip()}
        topics = [t for t in topics if t["id"] in selected]
        if not topics:
            print(f"No matching topics for {args.topics}", file=sys.stderr)
            return 1

    if args.only == "charts":
        existing = _load_existing_runs(runs_dir)
        write_csv(existing, csv_path)
        charts = generate_charts(existing, config.results_dir)
        print_summary_table(existing)
        print(f"Wrote {csv_path} and {len(charts)} charts.", flush=True)
        return 0

    wall_start = time.perf_counter()
    archs: list[str] = (
        ["single", "multi"]
        if args.only in {"all", "judge"}
        else [args.only]
    )

    with OllamaClient(
        base_url=config.ollama_base_url,
        default_model=config.model,
        default_num_ctx=config.num_ctx,
        default_temperature=config.temperature,
        timeout_s=config.request_timeout_s,
    ) as client:
        for topic in topics:
            tid = topic["id"]
            title = topic["title"]
            prompt = topic["prompt"]
            key_facts = topic["key_facts"]
            source_dir = config.data_dir / "sources" / tid
            store = LocalDocumentStore(source_dir)

            for arch in archs:
                out_file = _run_path(runs_dir, tid, arch)
                run: RunResult | None = None

                if args.only == "judge":
                    if not out_file.exists():
                        continue
                    run = RunResult.from_dict(json.loads(out_file.read_text(encoding="utf-8")))
                    if args.resume and run.judge is not None:
                        print(f"[skip-judge] {tid} ({arch}) already judged ({run.judge.overall}/10)", flush=True)
                        continue
                else:
                    if args.resume and out_file.exists():
                        existing_run = RunResult.from_dict(json.loads(out_file.read_text(encoding="utf-8")))
                        if existing_run.judge is not None:
                            print(
                                f"[skip] {tid} ({arch}) already complete: "
                                f"quality={existing_run.judge.overall}, latency={existing_run.latency_s}s, success={existing_run.success}",
                                flush=True,
                            )
                            continue
                        run = existing_run
                        print(f"[resume-judge] {tid} ({arch}) loaded run; judging now...", flush=True)
                    else:
                        print(f"[run] {tid} ({arch}) — {title}...", flush=True)
                        runner = run_single_agent if arch == "single" else run_multi_agent
                        run = runner(
                            topic_id=tid,
                            topic_title=title,
                            topic_prompt=prompt,
                            store=store,
                            client=client,
                            config=config,
                        )
                        _save_run(runs_dir, run)
                        print(
                            f"  -> done in {run.latency_s:.1f}s | calls={run.llm_calls} | "
                            f"tokens={run.total_tokens_generated} | valid_cites={len(run.valid_citations)} | "
                            f"success={run.success}",
                            flush=True,
                        )

                # Judge immediately after the run so each file is self-contained.
                if run is not None and run.judge is None:
                    j_start = time.perf_counter()
                    run.judge = judge_summary(
                        run=run,
                        topic_prompt=prompt,
                        key_facts=key_facts,
                        store=store,
                        client=client,
                        config=config,
                    )
                    j_elapsed = time.perf_counter() - j_start
                    _save_run(runs_dir, run)
                    print(
                        f"  -> judged in {j_elapsed:.1f}s | overall={run.judge.overall}/10 "
                        f"(faith={run.judge.faithfulness}, cite={run.judge.citation_accuracy}, cov={run.judge.coverage})",
                        flush=True,
                    )

                # Keep CSV updated incrementally after every completed run.
                all_runs = _load_existing_runs(runs_dir)
                write_csv(all_runs, csv_path)

    final_runs = _load_existing_runs(runs_dir)
    write_csv(final_runs, csv_path)
    generate_charts(final_runs, config.results_dir)
    print_summary_table(final_runs)
    print(f"Total wall time: {time.perf_counter() - wall_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
