"""Version B: Multi-agent LangGraph pipeline (Planner -> Researcher -> Writer -> Critic).

Why LangGraph with four specialized roles on the same 7B model?
Splitting planning, evidence extraction, drafting, and critique lets each
prompt stay focused on one job and adds a bounded Critic revision loop.
Running the exact same local model (`qwen2.5:7b-instruct`) across all four
nodes isolates the architectural effect from model capability.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any, Literal, TypedDict

from langgraph.graph import END, StateGraph

from agent_bench.citations import extract_citations
from agent_bench.config import BenchmarkConfig
from agent_bench.llm import ChatClient, UsageTracker
from agent_bench.metrics import RunResult, evaluate_success
from agent_bench.tools import LocalDocumentStore, ResearchToolkit


class MultiAgentState(TypedDict, total=False):
    """Shared state passed across Planner, Researcher, Writer, and Critic nodes."""

    topic_id: str
    topic_title: str
    topic_prompt: str
    available_files: list[str]
    plan: dict[str, Any]
    research_notes: str
    draft_summary: str
    critic_verdict: str
    critic_feedback: str
    revisions: int
    node_trace: list[dict[str, Any]]


PLANNER_SYSTEM = """You are the Planner in a local research pipeline.
Given a topic, task description, and the 5 available .txt filenames, return a JSON object with:
{
  "sub_questions": ["2 to 4 focused questions to answer"],
  "search_queries": ["2 to 3 concise keyword queries for search_docs"],
  "target_files": ["exact filenames from the available list to prioritize"]
}
Return valid JSON only."""

RESEARCHER_SYSTEM = """You are the Researcher in a local research pipeline.
You are given the full text of local .txt source files and a research plan.
Extract factual evidence, numbers, dates, mechanisms, and trade-offs into concise bulleted research notes.
Every bullet MUST end with its exact source filename in square brackets, e.g. [filename.txt].
Never invent facts or filenames."""

WRITER_SYSTEM = """You are the Writer in a local research pipeline.
Write a clear, well-structured cited research summary (200-350 words) strictly from the Researcher's notes.
Rules:
- Cite exact filenames inline in square brackets, e.g. [filename.txt].
- Cover all key sub-questions, quantitative figures, and trade-offs present in the notes.
- Cite at least 3 distinct real source files (ideally all 5 if supported by the notes).
- Never invent facts or filenames not present in the notes."""

CRITIC_SYSTEM = """You are the Critic in a local research pipeline.
Review the Writer's draft summary against the topic prompt, the list of valid filenames, and the research notes.
Check for:
1. Any fabricated or misspelled .txt citation not in the valid filenames list.
2. Fewer than 3 distinct valid source files cited.
3. Missing major sub-questions, unsupported claims, or overly brief output (<120 words).

Return valid JSON only:
{
  "verdict": "APPROVED" or "REVISE",
  "issues": ["list concrete issues if any, else empty"],
  "feedback": "short actionable revision instructions if REVISE, else empty string"
}"""


def _safe_parse_json(text: str) -> dict[str, Any]:
    """Parse JSON even if a small local model wraps it in markdown fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(cleaned[start : end + 1])
                return obj if isinstance(obj, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}


def make_writer_node(
    *,
    toolkit: ResearchToolkit,
    client: ChatClient,
    tracker: UsageTracker,
    config: BenchmarkConfig,
) -> Callable[[MultiAgentState], MultiAgentState]:
    """Build the Writer node.

    Why a factory: the v2 pipeline swaps only the Planner and Researcher, so it
    reuses this exact Writer (same prompt and token cap). Sharing the code keeps
    the v1 vs v2 comparison about the research step, not about Writer drift.
    """

    def writer_node(state: MultiAgentState) -> MultiAgentState:
        revision_num = int(state.get("revisions", 0))
        feedback = state.get("critic_feedback", "").strip()
        revision_block = ""
        if feedback:
            revision_block = (
                f"\n\nPrevious draft to improve:\n{state.get('draft_summary', '')}\n\n"
                f"Critic feedback (fix every item):\n{feedback}"
            )

        resp = client.chat(
            [
                {"role": "system", "content": WRITER_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Topic: {state['topic_title']}\n"
                        f"Task: {state['topic_prompt']}\n"
                        f"Valid source filenames: {', '.join(state['available_files'])}\n\n"
                        f"Research notes:\n{state.get('research_notes', '')}"
                        f"{revision_block}"
                    ),
                },
            ],
            model=config.model,
            temperature=config.temperature,
            num_predict=config.writer_num_predict,
            num_ctx=config.num_ctx,
        )
        tracker.record(resp)
        toolkit.write_summary(resp.content)
        trace = list(state.get("node_trace", []))
        trace.append({"node": "writer", "revision": revision_num, "chars": len(resp.content), "done_reason": resp.done_reason, "eval_count": resp.eval_count, "latency_s": round(resp.latency_s, 3), "output": resp.content})
        return {"draft_summary": resp.content, "node_trace": trace}

    return writer_node


def make_critic_node(
    *,
    client: ChatClient,
    tracker: UsageTracker,
    config: BenchmarkConfig,
) -> Callable[[MultiAgentState], MultiAgentState]:
    """Build the Critic node, shared unchanged by the v1 and v2 pipelines."""

    def critic_node(state: MultiAgentState) -> MultiAgentState:
        draft = state.get("draft_summary", "")
        cite_check = extract_citations(draft, state["available_files"])

        resp = client.chat(
            [
                {"role": "system", "content": CRITIC_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Topic: {state['topic_title']}\n"
                        f"Task: {state['topic_prompt']}\n"
                        f"Valid filenames: {', '.join(state['available_files'])}\n"
                        f"Automated citation check: valid={list(cite_check.valid_cited_files)}, "
                        f"invalid={list(cite_check.invalid_cited_files)}, "
                        f"words={len(draft.split())}\n\n"
                        f"Research notes:\n{state.get('research_notes', '')}\n\n"
                        f"Draft summary:\n{draft}"
                    ),
                },
            ],
            model=config.model,
            temperature=0.0,
            num_predict=config.critic_num_predict,
            num_ctx=config.num_ctx,
            format_json=True,
        )
        tracker.record(resp)
        parsed = _safe_parse_json(resp.content)
        verdict = str(parsed.get("verdict") or "APPROVED").upper().strip()
        if verdict not in {"APPROVED", "REVISE"}:
            verdict = "APPROVED"
        feedback = str(parsed.get("feedback") or "").strip()
        issues = parsed.get("issues") or []
        if not feedback and isinstance(issues, list) and issues:
            feedback = "; ".join(str(i) for i in issues)

        revisions = int(state.get("revisions", 0))
        next_revisions = revisions + 1 if verdict == "REVISE" and revisions < config.multi_max_revisions else revisions

        trace = list(state.get("node_trace", []))
        trace.append({"node": "critic", "verdict": verdict, "issues": issues, "feedback": feedback, "done_reason": resp.done_reason, "eval_count": resp.eval_count, "latency_s": round(resp.latency_s, 3), "output": resp.content})
        return {
            "critic_verdict": verdict,
            "critic_feedback": feedback,
            "revisions": next_revisions,
            "node_trace": trace,
        }

    return critic_node


def make_critic_router(
    config: BenchmarkConfig,
) -> Callable[[MultiAgentState], Literal["writer", "__end__"]]:
    """Build the bounded revision router used after the Critic in v1 and v2."""

    def route_after_critic(state: MultiAgentState) -> Literal["writer", "__end__"]:
        verdict = state.get("critic_verdict", "APPROVED")
        # Critic already incremented revisions when requesting a retry within budget.
        # Loop back to writer only if critic asked for REVISE and we haven't exceeded budget.
        critic_entries = [t for t in state.get("node_trace", []) if t.get("node") == "critic"]
        if verdict == "REVISE" and len(critic_entries) <= config.multi_max_revisions:
            return "writer"
        return "__end__"

    return route_after_critic


def build_multi_agent_graph(
    *,
    toolkit: ResearchToolkit,
    client: ChatClient,
    tracker: UsageTracker,
    config: BenchmarkConfig,
) -> Any:
    """Compile the 4-node LangGraph StateGraph (Planner -> Researcher -> Writer -> Critic)."""

    def planner_node(state: MultiAgentState) -> MultiAgentState:
        resp = client.chat(
            [
                {"role": "system", "content": PLANNER_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Topic: {state['topic_title']}\n"
                        f"Task: {state['topic_prompt']}\n"
                        f"Available files: {', '.join(state['available_files'])}"
                    ),
                },
            ],
            model=config.model,
            temperature=config.temperature,
            num_predict=config.planner_num_predict,
            num_ctx=config.num_ctx,
            format_json=True,
        )
        tracker.record(resp)
        plan = _safe_parse_json(resp.content)
        if not plan.get("search_queries"):
            plan["search_queries"] = [state["topic_title"]]
        trace = list(state.get("node_trace", []))
        trace.append({"node": "planner", "queries": plan.get("search_queries", []), "done_reason": resp.done_reason, "eval_count": resp.eval_count, "latency_s": round(resp.latency_s, 3), "output": resp.content})
        return {"plan": plan, "node_trace": trace}

    def researcher_node(state: MultiAgentState) -> MultiAgentState:
        plan = state.get("plan", {})
        queries = [str(q) for q in plan.get("search_queries", [])][:3]
        if not queries:
            queries = [state["topic_title"]]

        # Execute local BM25 searches via the shared toolkit.
        ranked_files: list[str] = []
        for q in queries:
            toolkit.search_docs(q)
            for hit in toolkit.store.search_docs(q, top_k=5):
                if hit.filename not in ranked_files:
                    ranked_files.append(hit.filename)

        # Also include any valid target_files explicitly named by the Planner.
        for f in plan.get("target_files", []):
            if str(f) in state["available_files"] and str(f) not in ranked_files:
                ranked_files.append(str(f))

        # Read all ranked files (up to all 5 local files) via toolkit.read_doc.
        doc_blocks: list[str] = []
        for fname in ranked_files[:5]:
            text = toolkit.read_doc(fname)
            if not text.startswith("ERROR:"):
                doc_blocks.append(f"=== FILE: {fname} ===\n{text}")

        sub_qs = plan.get("sub_questions", [])
        sub_q_text = "\n".join(f"- {q}" for q in sub_qs) if sub_qs else f"- {state['topic_prompt']}"

        resp = client.chat(
            [
                {"role": "system", "content": RESEARCHER_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Topic: {state['topic_title']}\n"
                        f"Sub-questions:\n{sub_q_text}\n\n"
                        f"Source documents:\n\n" + "\n\n".join(doc_blocks)
                    ),
                },
            ],
            model=config.model,
            temperature=config.temperature,
            num_predict=config.researcher_num_predict,
            num_ctx=config.num_ctx,
        )
        tracker.record(resp)
        trace = list(state.get("node_trace", []))
        trace.append({"node": "researcher", "docs_read": len(doc_blocks), "done_reason": resp.done_reason, "eval_count": resp.eval_count, "latency_s": round(resp.latency_s, 3), "output": resp.content})
        return {"research_notes": resp.content, "node_trace": trace}

    writer_node = make_writer_node(toolkit=toolkit, client=client, tracker=tracker, config=config)
    critic_node = make_critic_node(client=client, tracker=tracker, config=config)
    route_after_critic = make_critic_router(config)

    graph = StateGraph(MultiAgentState)
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("writer", writer_node)
    graph.add_node("critic", critic_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", "critic")
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {"writer": "writer", "__end__": END},
    )
    return graph.compile()


def run_multi_agent(
    *,
    topic_id: str,
    topic_title: str,
    topic_prompt: str,
    store: LocalDocumentStore,
    client: ChatClient,
    config: BenchmarkConfig,
) -> RunResult:
    """Execute Version B (LangGraph multi-agent pipeline) on one topic."""
    toolkit = ResearchToolkit(store)
    tracker = UsageTracker()
    start_time = time.perf_counter()

    app = build_multi_agent_graph(
        toolkit=toolkit,
        client=client,
        tracker=tracker,
        config=config,
    )

    error_msg: str | None = None
    final_state: MultiAgentState = {}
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

    combined_trace = list(toolkit.tool_trace) + list(final_state.get("node_trace", []))

    return RunResult(
        topic_id=topic_id,
        topic_title=topic_title,
        architecture="multi",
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
        trace=combined_trace,
    )
