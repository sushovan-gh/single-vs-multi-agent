"""Local LLM-as-judge scorer using qwen2.5:7b-instruct with a fixed 1-10 rubric.

Why a fixed additive rubric (Faithfulness 0-4 + Citation Accuracy 0-3 + Coverage 0-3)?
Asking a 7B model for a single vague "1-10 quality score" produces noisy,
compressed ratings (everything gets 7 or 8). Anchoring three concrete sub-scores
against the topic's key facts and real source files gives sharper, more
reproducible discrimination between Single and Multi-Agent summaries.
"""

from __future__ import annotations

import json
from typing import Any

from agent_bench.config import BenchmarkConfig
from agent_bench.llm import ChatClient
from agent_bench.metrics import JudgeScore, RunResult
from agent_bench.tools import LocalDocumentStore

JUDGE_SYSTEM_PROMPT = """You are an impartial, strict evaluator grading a cited research summary against 5 local source files and a list of expected key facts.

Score strictly on this 1-10 additive rubric:
1. faithfulness (0 to 4):
   - 4: Every factual claim and number matches the source files with zero unsupported claims.
   - 3: Mostly faithful; at most 1 minor imprecision.
   - 2: Noticeable unsupported claims or distorted figures.
   - 1: Major hallucinations or contradictions.
   - 0: Empty or mostly fabricated.
2. citation_accuracy (0 to 3):
   - 3: Claims are properly attributed to real [filename.txt] sources, covering >= 4 real files with zero fabricated filenames.
   - 2: Mostly accurate citations covering 3 real files, or minor attribution slips.
   - 1: Sparse citations (<3 real files) or inaccurate attribution.
   - 0: Missing citations or fabricated filenames.
3. coverage (0 to 3):
   - 3: Covers almost all expected key facts and trade-offs concisely and clearly.
   - 2: Covers most key facts but misses 1-2 important dimensions.
   - 1: Superficial coverage; misses many key facts.
   - 0: Off-topic or empty.

overall MUST equal faithfulness + citation_accuracy + coverage (clamped to 1..10 if summary is non-empty, or 1 if empty).

Return valid JSON only:
{
  "faithfulness": <number 0-4>,
  "citation_accuracy": <number 0-3>,
  "coverage": <number 0-3>,
  "overall": <number 1-10>,
  "rationale": "<2-3 sentences explaining exact strengths and flaws>"
}"""


def _parse_judge_json(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(cleaned[start : end + 1])
                return obj if isinstance(obj, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}


def _clamp(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, round(num, 2)))


def judge_summary(
    *,
    run: RunResult,
    topic_prompt: str,
    key_facts: list[str],
    store: LocalDocumentStore,
    client: ChatClient,
    config: BenchmarkConfig,
) -> JudgeScore:
    """Score a single RunResult with the local Qwen judge."""
    if not run.summary.strip():
        return JudgeScore(
            overall=1.0,
            faithfulness=0.0,
            citation_accuracy=0.0,
            coverage=0.0,
            rationale="Agent produced an empty summary.",
            raw_output="",
        )

    # Provide concise source excerpts (up to 900 chars per file) so all 5 files
    # plus key facts and the candidate summary fit comfortably in num_ctx.
    source_sections: list[str] = []
    for fname in store.filenames:
        text = store.read_doc(fname)
        excerpt = text[:1100] + ("..." if len(text) > 1100 else "")
        source_sections.append(f"--- {fname} ---\n{excerpt}")

    facts_block = "\n".join(f"- {f}" for f in key_facts)

    user_prompt = (
        f"Topic: {run.topic_title}\n"
        f"Task: {topic_prompt}\n\n"
        f"Expected key facts:\n{facts_block}\n\n"
        f"Automated citation check: valid_files={run.valid_citations}, "
        f"invalid_files={run.invalid_citations}, total_mentions={run.total_citation_mentions}\n\n"
        f"Source excerpts:\n" + "\n\n".join(source_sections) + "\n\n"
        f"Candidate summary to grade:\n{run.summary}"
    )

    resp = client.chat(
        [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        model=config.judge_model,
        temperature=config.judge_temperature,
        num_predict=config.judge_num_predict,
        num_ctx=config.num_ctx,
        format_json=True,
    )

    parsed = _parse_judge_json(resp.content)
    faith = _clamp(parsed.get("faithfulness"), 0.0, 4.0, 2.0)
    cite = _clamp(parsed.get("citation_accuracy"), 0.0, 3.0, 1.5)
    cov = _clamp(parsed.get("coverage"), 0.0, 3.0, 1.5)

    # Enforce rubric sum consistency so overall cannot drift from sub-scores.
    computed_overall = max(1.0, min(10.0, round(faith + cite + cov, 2)))
    rationale = str(parsed.get("rationale") or "No rationale returned.").strip()

    return JudgeScore(
        overall=computed_overall,
        faithfulness=faith,
        citation_accuracy=cite,
        coverage=cov,
        rationale=rationale,
        raw_output=resp.content,
    )
