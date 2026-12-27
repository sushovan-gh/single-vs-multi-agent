"""Unit tests for Version B (LangGraph Multi-Agent Pipeline) graph wiring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent_bench.agents.multi_agent import run_multi_agent
from agent_bench.config import BenchmarkConfig
from agent_bench.llm import LLMResponse
from agent_bench.tools import LocalDocumentStore


class SequenceMockClient:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.call_count = 0

    def chat(self, messages: list[dict[str, Any]], **_: Any) -> LLMResponse:
        self.call_count += 1
        return self._responses.pop(0)


def _make_store(tmp_path: Path) -> LocalDocumentStore:
    for i in range(1, 6):
        (tmp_path / f"src{i}.txt").write_text(f"Fact set {i} with numbers {i * 10}%.", encoding="utf-8")
    return LocalDocumentStore(tmp_path)


def test_multi_agent_approved_first_pass(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    summary_text = ("Comprehensive technical synthesis " * 25) + "[src1.txt] [src2.txt] [src3.txt] [src4.txt]."
    client = SequenceMockClient(
        [
            # Planner
            LLMResponse(
                content=json.dumps(
                    {
                        "sub_questions": ["Q1", "Q2"],
                        "search_queries": ["Fact set 1", "Fact set 2"],
                        "target_files": ["src1.txt", "src2.txt", "src3.txt"],
                    }
                ),
                eval_count=40,
            ),
            # Researcher
            LLMResponse(content="- Note 1 [src1.txt]\n- Note 2 [src2.txt]\n- Note 3 [src3.txt]", eval_count=60),
            # Writer
            LLMResponse(content=summary_text, eval_count=120),
            # Critic
            LLMResponse(content=json.dumps({"verdict": "APPROVED", "issues": [], "feedback": ""}), eval_count=20),
        ]
    )

    cfg = BenchmarkConfig(min_summary_words=40, min_distinct_valid_citations=3, multi_max_revisions=1)
    res = run_multi_agent(
        topic_id="t1",
        topic_title="Topic",
        topic_prompt="Prompt",
        store=store,
        client=client,
        config=cfg,
    )
    assert res.success is True
    assert res.llm_calls == 4
    assert res.revisions == 0
    assert res.total_tokens_generated == 240
    assert len(res.valid_citations) == 4
    assert any(t.get("node") == "critic" and "output" in t for t in res.trace)


def test_multi_agent_critic_triggers_bounded_revision(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    weak_draft = "Too short [src1.txt]."
    revised_draft = ("Improved full research summary " * 25) + "[src1.txt] [src2.txt] [src3.txt]."
    client = SequenceMockClient(
        [
            LLMResponse(content=json.dumps({"sub_questions": ["Q1"], "search_queries": ["Fact"]}), eval_count=30),
            LLMResponse(content="- Evidence [src1.txt] [src2.txt] [src3.txt]", eval_count=50),
            # Writer draft 1
            LLMResponse(content=weak_draft, eval_count=20),
            # Critic 1 -> REVISE
            LLMResponse(
                content=json.dumps({"verdict": "REVISE", "issues": ["Too short"], "feedback": "Expand and cite 3 files."}),
                eval_count=30,
            ),
            # Writer draft 2 (revision)
            LLMResponse(content=revised_draft, eval_count=110),
            # Critic 2 -> even if REVISE again, max_revisions=1 stops loop
            LLMResponse(
                content=json.dumps({"verdict": "REVISE", "issues": ["Minor style"], "feedback": "Polish."}),
                eval_count=25,
            ),
        ]
    )

    cfg = BenchmarkConfig(min_summary_words=40, min_distinct_valid_citations=3, multi_max_revisions=1)
    res = run_multi_agent(
        topic_id="t2",
        topic_title="Topic",
        topic_prompt="Prompt",
        store=store,
        client=client,
        config=cfg,
    )
    assert res.success is True
    assert res.llm_calls == 6
    assert res.revisions == 1
    assert res.total_tokens_generated == 265
