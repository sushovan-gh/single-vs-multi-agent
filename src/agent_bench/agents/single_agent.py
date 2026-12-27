"""Version A: Single Qwen2.5 7B agent in a ReAct tool-calling loop.

Why a single ReAct loop as the baseline?
It is the simplest agent pattern: one system prompt, one conversation history,
and three tools (`search_docs`, `read_doc`, `write_summary`). Comparing
it against a specialized multi-agent graph shows whether splitting roles pays
off enough to justify extra latency and token cost on a local 7B model.
"""

from __future__ import annotations

import json
import time
from typing import Any

from agent_bench.config import BenchmarkConfig
from agent_bench.llm import ChatClient, UsageTracker
from agent_bench.metrics import RunResult, evaluate_success
from agent_bench.tools import LocalDocumentStore, ResearchToolkit

SINGLE_SYSTEM_PROMPT = """You are a careful local research assistant.
You have NO web access. Answer strictly from the 5 local .txt source files available via your tools.

Workflow:
1. Call search_docs once to find relevant .txt filenames and snippets.
2. Call read_doc on the relevant .txt files (you may invoke read_doc for multiple files in one turn).
3. Call write_summary with your final cited research summary.

Citation and length rules:
- Cite sources inline using exact filenames in square brackets, e.g. [filename.txt].
- Cite at least 3 distinct real source files (ideally all 5 if relevant).
- Never invent filenames or facts not supported by the files you read.
- Write a concise, information-dense summary (160-250 words) covering key facts, figures, and trade-offs.
"""


def _coerce_args(raw_args: Any) -> dict[str, Any]:
    """Normalize Ollama tool_call arguments, which may arrive as dict or JSON str."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def run_single_agent(
    *,
    topic_id: str,
    topic_title: str,
    topic_prompt: str,
    store: LocalDocumentStore,
    client: ChatClient,
    config: BenchmarkConfig,
) -> RunResult:
    """Execute Version A (single ReAct agent) on one topic and return RunResult."""
    toolkit = ResearchToolkit(store)
    tracker = UsageTracker()
    start_time = time.perf_counter()

    user_prompt = (
        f"Research topic: {topic_title}\n"
        f"Task: {topic_prompt}\n\n"
        f"Use search_docs and read_doc on the 5 local .txt files, then submit your final cited summary with write_summary."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SINGLE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    tools = ResearchToolkit.ollama_tool_schemas()

    last_assistant_text = ""
    error_msg: str | None = None
    empty_retries = 0
    disable_tools_next_step = False
    llm_trace: list[dict[str, Any]] = [
        {"event": "prompt", "system": SINGLE_SYSTEM_PROMPT, "user": user_prompt}
    ]

    try:
        for step in range(1, config.single_max_steps + 1):
            step_tools = None if disable_tools_next_step else tools
            resp = client.chat(
                messages,
                model=config.model,
                tools=step_tools,
                temperature=config.temperature,
                num_predict=config.single_step_num_predict,
                num_ctx=config.num_ctx,
            )
            tracker.record(resp)
            llm_trace.append(
                {
                    "event": "llm_step",
                    "step": step,
                    "tools_enabled": step_tools is not None,
                    "done_reason": resp.done_reason,
                    "eval_count": resp.eval_count,
                    "prompt_eval_count": resp.prompt_eval_count,
                    "latency_s": round(resp.latency_s, 3),
                    "content": resp.content,
                    "tool_calls": resp.tool_calls,
                }
            )

            if resp.content:
                last_assistant_text = resp.content

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content}
            if resp.tool_calls:
                assistant_msg["tool_calls"] = resp.tool_calls
            messages.append(assistant_msg)

            if not resp.tool_calls:
                # Guard against an empty turn when Ollama silently drops a truncated
                # JSON tool call (done_reason == "length"). Retrying without tool schemas
                # lets the model emit its cited summary directly as assistant text.
                if not resp.content and empty_retries < 2 and step < config.single_max_steps:
                    empty_retries += 1
                    disable_tools_next_step = True
                    toolkit.tool_trace.append(
                        {"tool": "empty_turn_retry", "step": step, "done_reason": resp.done_reason}
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Write your final cited research summary directly now "
                                "(160-240 words) citing at least 3 real [filename.txt] files."
                            ),
                        }
                    )
                    continue
                break

            for tc in resp.tool_calls:
                fn = tc.get("function", {}) or {}
                name = str(fn.get("name") or "")
                args = _coerce_args(fn.get("arguments"))

                if name == "search_docs":
                    output = toolkit.search_docs(str(args.get("query") or topic_title))
                elif name == "read_doc":
                    output = toolkit.read_doc(str(args.get("filename") or ""))
                elif name == "write_summary":
                    output = toolkit.write_summary(str(args.get("summary") or ""))
                else:
                    output = f"ERROR: Unknown tool '{name}'."
                    toolkit.tool_trace.append({"tool": name, "error": "unknown_tool", "step": step})

                messages.append({"role": "tool", "name": name, "content": output})

            if toolkit.final_summary is not None:
                break
    except Exception as exc:  # noqa: BLE001
        error_msg = f"{type(exc).__name__}: {exc}"

    elapsed = time.perf_counter() - start_time
    used_tool = toolkit.final_summary is not None
    summary = toolkit.final_summary if used_tool else last_assistant_text

    success, failure_reasons, cite_report, word_count = evaluate_success(
        summary or "",
        store.filenames,
        min_words=config.min_summary_words,
        min_distinct_valid_citations=config.min_distinct_valid_citations,
        error=error_msg,
    )

    return RunResult(
        topic_id=topic_id,
        topic_title=topic_title,
        architecture="single",
        summary=summary or "",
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
        used_write_summary_tool=used_tool,
        revisions=0,
        error=error_msg,
        trace=list(toolkit.tool_trace) + llm_trace,
    )
