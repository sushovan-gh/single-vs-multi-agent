"""Unit tests for Version A (Single ReAct Agent) with a mocked LLM client."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_bench.agents.single_agent import run_single_agent
from agent_bench.config import BenchmarkConfig
from agent_bench.llm import LLMResponse
from agent_bench.tools import LocalDocumentStore


class MockChatClient:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []
        self.kwargs: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self.calls.append(messages)
        self.kwargs.append(kwargs)
        if not self._responses:
            return LLMResponse(content="", eval_count=0)
        return self._responses.pop(0)


def _make_store(tmp_path: Path) -> LocalDocumentStore:
    for name in ["doc1.txt", "doc2.txt", "doc3.txt", "doc4.txt", "doc5.txt"]:
        (tmp_path / name).write_text(f"Detailed technical evidence inside {name}.", encoding="utf-8")
    return LocalDocumentStore(tmp_path)


def test_single_agent_happy_path(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    long_summary = (
        "This research summary synthesizes local evidence across multiple dimensions "
        "including performance, cost, scalability, and operational trade-offs [doc1.txt]. "
        "Quantitative comparisons confirm clear strengths in efficiency and lifecycle "
        "reliability under realistic workloads [doc2.txt]. Additional operational analysis "
        "highlights deployment bottlenecks, maintenance overhead, and adoption constraints "
        "that engineering teams must weigh carefully before rollout [doc3.txt]. "
        "Taken together, the sources show that hybrid strategies outperform one-size-fits-all "
        "architectures across both capital expenditure and long-term resilience [doc1.txt, doc2.txt, doc3.txt]."
    )
    client = MockChatClient(
        [
            LLMResponse(
                content="",
                tool_calls=[{"function": {"name": "search_docs", "arguments": {"query": "evidence"}}}],
                eval_count=25,
                prompt_eval_count=200,
            ),
            LLMResponse(
                content="",
                tool_calls=[
                    {"function": {"name": "read_doc", "arguments": {"filename": "doc1.txt"}}},
                    {"function": {"name": "read_doc", "arguments": {"filename": "doc2.txt"}}},
                    {"function": {"name": "read_doc", "arguments": {"filename": "doc3.txt"}}},
                ],
                eval_count=40,
                prompt_eval_count=350,
            ),
            LLMResponse(
                content="",
                tool_calls=[{"function": {"name": "write_summary", "arguments": {"summary": long_summary}}}],
                eval_count=150,
                prompt_eval_count=500,
            ),
        ]
    )

    cfg = BenchmarkConfig(min_summary_words=40, min_distinct_valid_citations=3)
    res = run_single_agent(
        topic_id="t1",
        topic_title="Test Topic",
        topic_prompt="Summarize the evidence.",
        store=store,
        client=client,
        config=cfg,
    )

    assert res.success is True
    assert res.used_write_summary_tool is True
    assert res.llm_calls == 3
    assert res.total_tokens_generated == 215
    assert set(res.valid_citations) == {"doc1.txt", "doc2.txt", "doc3.txt"}
    assert len(res.docs_read) == 3


def test_single_agent_fails_on_fabricated_citation(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    bad_summary = ("Valid words " * 45) + "[doc1.txt] [doc2.txt] [doc3.txt] [ghost.txt]"
    client = MockChatClient([LLMResponse(content=bad_summary, eval_count=90)])

    cfg = BenchmarkConfig(min_summary_words=40, min_distinct_valid_citations=3)
    res = run_single_agent(
        topic_id="t2",
        topic_title="Test Topic",
        topic_prompt="Summarize.",
        store=store,
        client=client,
        config=cfg,
    )
    assert res.success is False
    assert res.invalid_citations == ["ghost.txt"]
    assert any("fabricated_citations" in r for r in res.failure_reasons)


def test_single_agent_recovers_after_five_reads_and_truncated_tool_call(tmp_path: Path) -> None:
    """Regression test: 1 search + 5 reads + truncated write_summary empty turn recovers without tools."""
    store = _make_store(tmp_path)
    recovered_summary = (
        "This recovered research summary synthesizes local evidence across all five files "
        "including performance metrics, capital costs, and operational limits [doc1.txt]. "
        "Lifecycle reliability and efficiency comparisons confirm distinct strengths across "
        "short-duration and long-duration workloads [doc2.txt]. Additional engineering analysis "
        "covers maintenance overhead, permitting bottlenecks, and deployment timelines [doc3.txt]. "
        "Taken together, hybrid adoption balances capital expenditure and resilience [doc4.txt] [doc5.txt]."
    )
    client = MockChatClient(
        [
            LLMResponse(
                content="",
                tool_calls=[{"function": {"name": "search_docs", "arguments": {"query": "evidence"}}}],
                eval_count=20,
                done_reason="stop",
            ),
            *[
                LLMResponse(
                    content="",
                    tool_calls=[{"function": {"name": "read_doc", "arguments": {"filename": f"doc{i}.txt"}}}],
                    eval_count=15,
                    done_reason="stop",
                )
                for i in range(1, 6)
            ],
            # Step 7: Ollama drops truncated write_summary tool call on length cap
            LLMResponse(content="", tool_calls=[], eval_count=512, done_reason="length"),
            # Step 8: Retry with tools=None emits cited summary directly
            LLMResponse(content=recovered_summary, tool_calls=[], eval_count=130, done_reason="stop"),
        ]
    )

    cfg = BenchmarkConfig(min_summary_words=40, min_distinct_valid_citations=3)
    res = run_single_agent(
        topic_id="t3",
        topic_title="Test Topic",
        topic_prompt="Summarize all five files.",
        store=store,
        client=client,
        config=cfg,
    )

    assert res.success is True
    assert res.llm_calls == 8
    assert len(res.docs_read) == 5
    assert len(res.valid_citations) == 5
    # Verify recovery turn explicitly disabled tool schemas to prevent re-truncation.
    assert client.kwargs[-1].get("tools") is None
    assert any(t.get("event") == "llm_step" and t.get("done_reason") == "length" for t in res.trace)
