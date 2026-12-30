"""Pure helpers for the v2 per-file Researcher: plan parsing, file order, notes cleanup, merge.

Why keep this logic out of the LangGraph nodes?
Everything here is deterministic string handling. Keeping it free of Ollama
calls means it can be unit-tested in CI, and it makes the v2 design explicit:
the model only *extracts* facts from one file at a time, while code decides
attribution and how notes are combined.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from agent_bench.tools import LocalDocumentStore

# Bracketed or parenthesised citations of .txt files, e.g. "[a.txt]", "([a.txt])",
# "[source: a.txt, b.txt]". They are stripped and re-added by code (see below).
_CITATION_RE = re.compile(r"\(?\[[^\]\n]*?\.txt[^\]\n]*\]\)?", re.IGNORECASE)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*\u2022]+|\d+[.)])\s*")
_MIN_NOTE_WORDS = 3


@dataclass(frozen=True)
class CompactPlan:
    """Planner output after parsing, with a flag for whether we had to fall back."""

    sub_questions: list[str]
    search_queries: list[str]
    used_fallback: bool


def _parse_json_object(text: str) -> dict[str, object]:
    """Parse a JSON object, tolerating markdown fences or extra prose around it."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").removeprefix("json").strip()
    for candidate in (cleaned, cleaned[cleaned.find("{") : cleaned.rfind("}") + 1]):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return {}


def _str_list(value: object, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    items = [str(v).strip() for v in value if str(v).strip()]
    return items[:limit]


def parse_compact_plan(text: str, *, topic_title: str, topic_prompt: str) -> CompactPlan:
    """Parse the v2 Planner's compact JSON (`q` / `k` keys).

    Why accept the v1 long keys too: a 7B model sometimes ignores the requested
    key names. Why fall back instead of failing: a missing plan should only make
    retrieval less targeted, never stop the run (v1 runs stalled after a
    truncated plan).
    """
    obj = _parse_json_object(text)
    questions = _str_list(obj.get("q", obj.get("sub_questions")), 4)
    queries = _str_list(obj.get("k", obj.get("search_queries")), 3)
    used_fallback = not questions or not queries
    if not questions:
        questions = [topic_prompt]
    if not queries:
        queries = [topic_title]
    return CompactPlan(sub_questions=questions, search_queries=queries, used_fallback=used_fallback)


def order_files(store: LocalDocumentStore, queries: Sequence[str]) -> list[str]:
    """Return every source file, BM25-ranked for the plan's queries first.

    Why read all files anyway: with only 5 small files, skipping one risks
    missing a key fact, and per-file calls are cheap. Ranking still matters
    because the merged notes keep this order, so the most relevant files are
    what the Writer sees first.
    """
    ordered: list[str] = []
    for query in queries:
        for hit in store.search_docs(query, top_k=len(store.filenames)):
            if hit.filename not in ordered:
                ordered.append(hit.filename)
    ordered.extend(f for f in store.filenames if f not in ordered)
    return ordered


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def clean_file_notes(
    raw: str,
    filename: str,
    *,
    truncated: bool = False,
    max_notes: int = 6,
) -> list[str]:
    """Turn one file's raw notes into clean bullets that all cite `filename`.

    Why re-cite in code: the model saw only `filename` in this call, so every
    note must come from it. Stripping whatever citation the model wrote and
    appending the right one makes attribution correct by construction; v1's
    single big call could (and did) lose or garble citations.
    Why drop the last bullet when `truncated`: a note cut off by the token cap
    is often a half sentence or a half number, which the Writer would repeat.
    """
    if raw.strip().strip(".").upper() == "NONE":
        return []
    bullets: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        body = _BULLET_PREFIX_RE.sub("", stripped)
        body = _CITATION_RE.sub("", body).replace("**", "").strip()
        body = re.sub(r"\s+", " ", body).rstrip(" ;,")
        if len(body.split()) < _MIN_NOTE_WORDS:
            continue
        if body.endswith(":"):
            continue  # a heading such as "Key findings:" carries no fact
        bullets.append(body)
    if truncated and bullets:
        bullets = bullets[:-1]

    seen: set[str] = set()
    unique: list[str] = []
    for body in bullets:
        key = _normalise(body)
        if key in seen:
            continue
        seen.add(key)
        unique.append(f"{body} [{filename}]")
    return unique[:max_notes]


def merge_notes(notes_by_file: dict[str, list[str]], file_order: Iterable[str]) -> str:
    """Combine per-file notes into one cited notes block for the Writer.

    Why deterministic instead of another LLM call: merging is concatenation
    plus de-duplication. An extra 7B call would cost minutes on CPU and could
    drop or re-attribute facts, which is exactly what v2 is trying to avoid.
    Notes repeated across files are kept once, under the first file.
    """
    seen: set[str] = set()
    lines: list[str] = []
    for filename in file_order:
        for note in notes_by_file.get(filename, []):
            key = _normalise(_CITATION_RE.sub("", note))
            if key in seen:
                continue
            seen.add(key)
            lines.append(f"- {note}")
    return "\n".join(lines)
