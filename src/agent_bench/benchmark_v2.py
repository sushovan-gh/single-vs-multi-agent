"""Resumable runner for the v2 multi-agent pipeline on a topic subset.

Why a separate runner and results folder?
v1 runs live in `results/runs/` and feed the published v1 tables and charts.
v2 writes to `results/runs_v2/` so it can never overwrite or mix with them.
Each topic is saved as soon as it finishes and again after judging, so a run
interrupted by the machine sleeping or a restart resumes with `--resume`
without redoing finished work.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from agent_bench.agents.multi_agent_v2 import ARCHITECTURE_V2, run_multi_agent_v2
from agent_bench.benchmark import load_topics
from agent_bench.config import BenchmarkConfig
from agent_bench.judge import judge_summary
from agent_bench.llm import OllamaClient
from agent_bench.metrics import RunResult
from agent_bench.tools import LocalDocumentStore

# Why these 6 topics (about 3-4 h of CPU time instead of ~8 h for all 15):
# - topic_02, topic_04, topic_06, topic_11: v1 multi timed out with no summary,
#   while v1 single succeeded, so they test whether the fix removes the failure.
# - topic_15: v1 multi finished but cited zero files (failed success check).
# - topic_03: v1 multi succeeded (10/10), a control that v2 must not make worse.
V2_DEFAULT_TOPICS: tuple[str, ...] = (
    "topic_02",
    "topic_03",
    "topic_04",
    "topic_06",
    "topic_11",
    "topic_15",
)


def run_path(runs_dir: Path, topic_id: str) -> Path:
    """Path of the one-file-per-run JSON record for a topic."""
    return runs_dir / f"{topic_id}_{ARCHITECTURE_V2}.json"


def _save(runs_dir: Path, run: RunResult) -> None:
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_path(runs_dir, run.topic_id).write_text(json.dumps(run.to_dict(), indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the v2 multi-agent pipeline (per-file Researcher).")
    parser.add_argument("--topics", default=",".join(V2_DEFAULT_TOPICS), help="Comma-separated topic IDs.")
    parser.add_argument("--resume", action="store_true", help="Skip topics already run and judged.")
    args = parser.parse_args(argv)

    config = BenchmarkConfig()
    runs_dir = config.results_dir / "runs_v2"
    wanted = [t.strip() for t in args.topics.split(",") if t.strip()]
    topics = [t for t in load_topics(config.topics_file) if t["id"] in wanted]
    if not topics:
        print(f"No matching topics for {args.topics}", file=sys.stderr)
        return 1

    with OllamaClient(
        base_url=config.ollama_base_url,
        default_model=config.model,
        default_num_ctx=config.num_ctx,
        default_temperature=config.temperature,
        timeout_s=config.v2_request_timeout_s,
    ) as client:
        for topic in topics:
            tid = topic["id"]
            store = LocalDocumentStore(config.data_dir / "sources" / tid)
            path = run_path(runs_dir, tid)
            run: RunResult | None = None
            if args.resume and path.exists():
                run = RunResult.from_dict(json.loads(path.read_text(encoding="utf-8")))
                if run.judge is not None:
                    print(f"[skip] {tid} ({ARCHITECTURE_V2}) already judged: {run.judge.overall}/10", flush=True)
                    continue
                print(f"[resume-judge] {tid} ({ARCHITECTURE_V2}) loaded run; judging now...", flush=True)
            if run is None:
                print(f"[run] {tid} ({ARCHITECTURE_V2}) - {topic['title']}...", flush=True)
                run = run_multi_agent_v2(
                    topic_id=tid,
                    topic_title=topic["title"],
                    topic_prompt=topic["prompt"],
                    store=store,
                    client=client,
                    config=config,
                )
                _save(runs_dir, run)
                print(
                    f"  -> done in {run.latency_s:.1f}s | calls={run.llm_calls} | tokens={run.total_tokens_generated} "
                    f"| valid_cites={len(run.valid_citations)} | success={run.success} | error={run.error}",
                    flush=True,
                )
            j_start = time.perf_counter()
            run.judge = judge_summary(
                run=run,
                topic_prompt=topic["prompt"],
                key_facts=topic["key_facts"],
                store=store,
                client=client,
                config=config,
            )
            _save(runs_dir, run)
            print(
                f"  -> judged in {time.perf_counter() - j_start:.1f}s | overall={run.judge.overall}/10",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
