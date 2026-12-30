"""Version B v2: multi-agent pipeline with a compact Planner and a per-file Researcher.

Why a v2 instead of editing v1?
The published v1 numbers must stay reproducible. In v1, 11 of 15 runs failed
the same way: the Planner hit its 160-token cap, then the Researcher read all
5 files in one call with a 512-token budget and ran past the 600 s request
timeout on CPU. v2 changes only those two steps:

1. Planner: a compact JSON plan (`q` questions, `k` keyword queries) with a
   256-token cap, so it finishes instead of truncating.
2. Researcher: one short call per source file (cap ~224 tokens), then a
   deterministic merge. Each call sees ~600 prompt tokens instead of ~2,500,
   so no single request comes near the timeout, and citations are attached by
   code (see `agent_bench.notes`).

The Writer and Critic are the exact v1 nodes, imported from `multi_agent`.
Graph: Planner -> Researcher (5 calls) -> Merge (no LLM) -> Writer -> Critic.
"""

from __future__ import annotations

import time
from typing import Any

import httpx
from langgraph.graph import END, StateGraph

from agent_bench.agents.multi_agent import (
    MultiAgentState,
    make_critic_node,
    make_critic_router,
    make_writer_node,
)
from agent_bench.config import BenchmarkConfig
from agent_bench.llm import ChatClient, UsageTracker
from agent_bench.metrics import RunResult, evaluate_success
from agent_bench.notes import clean_file_notes, merge_notes, order_files, parse_compact_plan
from agent_bench.tools import LocalDocumentStore, ResearchToolkit

ARCHITECTURE_V2 = "multi_v2"

PLANNER_V2_SYSTEM = """You are the Planner in a local research pipeline.
Return compact JSON only, with exactly these two keys:
{"q": ["2 to 3 research questions, max 12 words each"], "k": ["2 to 3 keyword search queries, max 5 words each"]}
No other keys, no explanations, no markdown."""

RESEARCHER_V2_SYSTEM = """You are the Researcher in a local research pipeline. You read ONE source file at a time.
Write 3 to 5 bullet notes (max 25 words each) with the facts from this file that help answer the questions:
numbers, dates, mechanisms, and trade-offs.
Start each bullet with "- " and end it with the file's exact name in square brackets.
Use only this file and never invent facts. If nothing in the file is relevant, reply with exactly NONE."""


class MultiAgentV2State(MultiAgentState, total=False):
    """v1 state plus the per-file notes the v2 Researcher produces."""

    file_order: list[str]
    notes_by_file: dict[str, list[str]]


def build_multi_agent_v2_graph(
    *,
    toolkit: ResearchToolkit,
    client: ChatClient,
    tracker: UsageTracker,
    config: BenchmarkConfig,
) -> Any:
    """Compile the v2 StateGraph (Planner -> Researcher -> Merge -> Writer -> Critic)."""

    def planner_node(state: MultiAgentV2State) -> MultiAgentV2State:
        resp = client.chat(
            [
                {"role": "system", "content": PLANNER_V2_SYSTEM},
                {
                    "role": "user",
                    "content": f"Topic: {state['topic_title']}\nTask: {state['topic_prompt']}",
                },
            ],
            model=config.model,
            temperature=config.temperature,
            num_predict=config.planner_v2_num_predict,
            num_ctx=config.num_ctx,
            format_json=True,
        )
        tracker.record(resp)
        plan = parse_compact_plan(
            resp.content, topic_title=state["topic_title"], topic_prompt=state["topic_prompt"]
        )
        trace = list(state.get("node_trace", []))
        trace.append(
            {
                "node": "planner",
                "queries": plan.search_queries,
                "used_fallback": plan.used_fallback,
                "done_reason": resp.done_reason,
                "eval_count": resp.eval_count,
                "latency_s": round(resp.latency_s, 3),
                "output": resp.content,
            }
        )
        return {
            "plan": {"sub_questions": plan.sub_questions, "search_queries": plan.search_queries},
            "node_trace": trace,
        }

    def researcher_node(state: MultiAgentV2State) -> MultiAgentV2State:
        """Take short notes from each file in its own LLM call.

        Why catch HTTP errors per file: one slow file should cost that file's
        notes, not the whole run (in v1 one timeout ended the run with nothing).
        The error is kept in the trace so it still shows up in the report.
        """
        plan = state.get("plan", {})
        queries = [str(q) for q in plan.get("search_queries", [])] or [state["topic_title"]]
        for query in queries:
            toolkit.search_docs(query)  # logged in the tool trace, like v1
        file_order = order_files(toolkit.store, queries)
        questions = "\n".join(f"- {q}" for q in plan.get("sub_questions", [state["topic_prompt"]]))

        trace = list(state.get("node_trace", []))
        notes_by_file: dict[str, list[str]] = {}
        for filename in file_order:
            text = toolkit.read_doc(filename)
            if text.startswith("ERROR:"):
                continue
            entry: dict[str, Any] = {"node": "researcher_file", "file": filename}
            try:
                resp = client.chat(
                    [
                        {"role": "system", "content": RESEARCHER_V2_SYSTEM},
                        {
                            "role": "user",
                            "content": (
                                f"Topic: {state['topic_title']}\n"
                                f"Questions:\n{questions}\n\n"
                                f"File name: {filename}\n"
                                f"=== FILE: {filename} ===\n{text}"
                            ),
                        },
                    ],
                    model=config.model,
                    temperature=config.temperature,
                    num_predict=config.researcher_v2_file_num_predict,
                    num_ctx=config.num_ctx,
                )
            except httpx.HTTPError as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
                trace.append(entry)
                continue
            tracker.record(resp)
            notes = clean_file_notes(
                resp.content,
                filename,
                truncated=resp.done_reason == "length",
                max_notes=config.researcher_v2_max_notes_per_file,
            )
            notes_by_file[filename] = notes
            entry.update(
                {
                    "notes_kept": len(notes),
                    "done_reason": resp.done_reason,
                    "eval_count": resp.eval_count,
                    "prompt_eval_count": resp.prompt_eval_count,
                    "latency_s": round(resp.latency_s, 3),
                    "output": resp.content,
                }
            )
            trace.append(entry)
        return {"file_order": file_order, "notes_by_file": notes_by_file, "node_trace": trace}

    def merge_node(state: MultiAgentV2State) -> MultiAgentV2State:
        merged = merge_notes(state.get("notes_by_file", {}), state.get("file_order", []))
        trace = list(state.get("node_trace", []))
        trace.append(
            {
                "node": "merge",
                "llm_call": False,
                "notes": merged.count("\n") + 1 if merged else 0,
                "files_with_notes": sum(1 for v in state.get("notes_by_file", {}).values() if v),
                "output": merged,
            }
        )
        return {"research_notes": merged, "node_trace": trace}

    graph = StateGraph(MultiAgentV2State)
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("merge", merge_node)
    graph.add_node(
        "writer", make_writer_node(toolkit=toolkit, client=client, tracker=tracker, config=config)
    )
    graph.add_node("critic", make_critic_node(client=client, tracker=tracker, config=config))

    graph.set_entry_point("planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "merge")
    graph.add_edge("merge", "writer")
    graph.add_edge("writer", "critic")
    graph.add_conditional_edges(
        "critic", make_critic_router(config), {"writer": "writer", "__end__": END}
    )
    return graph.compile()


def run_multi_agent_v2(
    *,
    topic_id: str,
    topic_title: str,
    topic_prompt: str,
    store: LocalDocumentStore,
    client: ChatClient,
    config: BenchmarkConfig,
) -> RunResult:
    """Execute the v2 multi-agent pipeline on one topic and score it like v1."""
    toolkit = ResearchToolkit(store)
    tracker = UsageTracker()
    start_time = time.perf_counter()
    app = build_multi_agent_v2_graph(toolkit=toolkit, client=client, tracker=tracker, config=config)

    error_msg: str | None = None
    final_state: MultiAgentV2State = {}
    try:
        final_state = app.invoke(
            {
                "topic_id": topic_id,
                "topic_title": topic_title,
                "topic_prompt": topic_prompt,
                "available_files": store.filenames,
                "revisions": 0,
                "node_trace": [],
            }
        )
    except Exception as exc:  # noqa: BLE001
        error_msg = f"{type(exc).__name__}: {exc}"

    elapsed = time.perf_counter() - start_time
    summary = (toolkit.final_summary or final_state.get("draft_summary") or "").strip()
    success, failure_reasons, cite_report, word_count = evaluate_success(
        summary,
        store.filenames,
        min_words=config.min_summary_words,
        min_distinct_valid_citations=config.min_distinct_valid_citations,
        error=error_msg,
    )
    return RunResult(
        topic_id=topic_id,
        topic_title=topic_title,
        architecture=ARCHITECTURE_V2,
        summary=summary,
        latency_s=round(elapsed, 3),
        total_tokens_generated=tracker.eval_tokens,
        prompt_tokens=tracker.prompt_tokens,
        llm_calls=tracker.llm_calls,
        docs_read=list(toolkit.docs_read),
        valid_citations=list(cite_report.valid_cited_files),
        invalid_citations=list(cite_report.invalid_cited_files),
        total_citation_mentions=cite_report.total_citation_mentions,
        word_count=word_count,
        success=success,
        failure_reasons=failure_reasons,
        used_write_summary_tool=toolkit.final_summary is not None,
        revisions=int(final_state.get("revisions", 0)),
        error=error_msg,
        trace=list(toolkit.tool_trace) + list(final_state.get("node_trace", [])),
    )
