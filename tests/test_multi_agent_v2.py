"""Graph wiring tests for the v2 multi-agent pipeline with a mocked LLM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from agent_bench.agents.multi_agent_v2 import ARCHITECTURE_V2, run_multi_agent_v2
from agent_bench.config import BenchmarkConfig
from agent_bench.llm import LLMResponse


class ScriptedClient:
    """Returns responses by role, so the test does not depend on file order."""

    def __init__(self, *, fail_file: str | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_file = fail_file
        self.critic_calls = 0

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        system = messages[0]["content"]
        user = messages[1]["content"]
        self.calls.append({"system": system[:40], "num_predict": kwargs.get("num_predict")})
        if system.startswith("You are the Planner"):
            return LLMResponse(content=json.dumps({"q": ["Q1"], "k": ["fact"]}), eval_count=30, done_reason="stop")
        if system.startswith("You are the Researcher"):
            fname = user.split("File name: ")[1].splitlines()[0]
            if fname == self.fail_file:
                raise httpx.ReadTimeout("timed out")
            return LLMResponse(content=f"- Number {fname[3]} matters a lot\n- Second fact for it", eval_count=20, done_reason="stop")
        if system.startswith("You are the Writer"):
            cites = " ".join(f"[src{i}.txt]" for i in range(1, 5))
            return LLMResponse(content=("Grounded synthesis sentence. " * 30) + cites, eval_count=100, done_reason="stop")
        self.critic_calls += 1
        return LLMResponse(content=json.dumps({"verdict": "APPROVED", "issues": [], "feedback": ""}), eval_count=10)


def _store(tmp_path: Path) -> Any:
    from agent_bench.tools import LocalDocumentStore

    for i in range(1, 6):
        (tmp_path / f"src{i}.txt").write_text(f"Fact set {i} with numbers {i * 10}%.", encoding="utf-8")
    return LocalDocumentStore(tmp_path)


def _cfg() -> BenchmarkConfig:
    return BenchmarkConfig(min_summary_words=40, min_distinct_valid_citations=3, multi_max_revisions=1)


def test_v2_makes_one_researcher_call_per_file(tmp_path: Path) -> None:
    client = ScriptedClient()
    res = run_multi_agent_v2(topic_id="t", topic_title="T", topic_prompt="P", store=_store(tmp_path), client=client, config=_cfg())
    assert res.architecture == ARCHITECTURE_V2
    assert res.success is True
    # planner + 5 per-file researcher calls + writer + critic; merge uses no LLM
    assert res.llm_calls == 8
    assert res.total_tokens_generated == 30 + 5 * 20 + 100 + 10
    researcher_caps = [c["num_predict"] for c in client.calls if c["system"].startswith("You are the Researcher")]
    assert researcher_caps == [_cfg().researcher_v2_file_num_predict] * 5
    merge = next(t for t in res.trace if t.get("node") == "merge")
    assert merge["files_with_notes"] == 5
    assert "[src1.txt]" in merge["output"] and "[src5.txt]" in merge["output"]
    assert sorted(res.docs_read) == [f"src{i}.txt" for i in range(1, 6)]


def test_v2_survives_one_file_timeout(tmp_path: Path) -> None:
    client = ScriptedClient(fail_file="src3.txt")
    res = run_multi_agent_v2(topic_id="t", topic_title="T", topic_prompt="P", store=_store(tmp_path), client=client, config=_cfg())
    assert res.error is None
    assert res.success is True
    assert res.llm_calls == 7
    failed = [t for t in res.trace if t.get("node") == "researcher_file" and "error" in t]
    assert [t["file"] for t in failed] == ["src3.txt"]
    merge = next(t for t in res.trace if t.get("node") == "merge")
    assert "[src3.txt]" not in merge["output"]
