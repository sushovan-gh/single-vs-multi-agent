"""Local document store and tools shared by both single- and multi-agent runs.

Why BM25 instead of vector embeddings for `search_docs`?
Each topic has only 5 local text files (~350-500 words each). Pure-Python
BM25 gives deterministic, sub-millisecond exact keyword retrieval with zero
extra Ollama embedding calls, keeping the benchmark focused strictly on
agent-architecture differences rather than embedding latency.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class SearchHit:
    """Single ranked document hit returned by `search_docs`."""

    filename: str
    score: float
    snippet: str


class LocalDocumentStore:
    """Read-only local corpus of .txt files for a single benchmark topic."""

    def __init__(self, source_dir: Path) -> None:
        self.source_dir = source_dir
        self._docs: dict[str, str] = {}
        for path in sorted(source_dir.glob("*.txt")):
            self._docs[path.name] = path.read_text(encoding="utf-8")
        if not self._docs:
            raise FileNotFoundError(f"No .txt source files found in {source_dir}")

        self._tokenized: dict[str, list[str]] = {
            name: _tokenize(text) for name, text in self._docs.items()
        }
        self._doc_freqs: Counter[str] = Counter()
        for tokens in self._tokenized.values():
            for term in set(tokens):
                self._doc_freqs[term] += 1
        self._avg_len = sum(len(t) for t in self._tokenized.values()) / len(self._tokenized)

    @property
    def filenames(self) -> list[str]:
        return list(self._docs.keys())

    def search_docs(self, query: str, top_k: int = 5) -> list[SearchHit]:
        """Rank local .txt files with Okapi BM25 and return short snippets."""
        query_terms = _tokenize(query)
        n_docs = len(self._docs)
        k1 = 1.5
        b = 0.75

        scored: list[SearchHit] = []
        for name, tokens in self._tokenized.items():
            tf = Counter(tokens)
            doc_len = len(tokens) or 1
            score = 0.0
            for term in query_terms:
                if term not in tf:
                    continue
                df = self._doc_freqs[term]
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                freq = tf[term]
                denom = freq + k1 * (1.0 - b + b * doc_len / max(self._avg_len, 1.0))
                score += idf * (freq * (k1 + 1.0)) / denom

            snippet = self._best_snippet(self._docs[name], query_terms)
            scored.append(SearchHit(filename=name, score=round(score, 4), snippet=snippet))

        scored.sort(key=lambda h: (-h.score, h.filename))
        return scored[:top_k]

    def read_doc(self, filename: str) -> str:
        """Return full text of a source file, or an explicit error message."""
        clean = Path(filename).name
        if clean in self._docs:
            return self._docs[clean]
        # Case-insensitive fallback if model changes capitalization.
        for real_name, text in self._docs.items():
            if real_name.lower() == clean.lower():
                return text
        available = ", ".join(self.filenames)
        return f"ERROR: File '{filename}' not found. Available files: {available}"

    def _best_snippet(self, text: str, query_terms: list[str], max_chars: int = 260) -> str:
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not paragraphs:
            return text[:max_chars].strip()
        if not query_terms:
            return paragraphs[0][:max_chars].strip()

        term_set = set(query_terms)
        best_para = max(
            paragraphs,
            key=lambda p: sum(1 for tok in _tokenize(p) if tok in term_set),
        )
        if len(best_para) <= max_chars:
            return best_para
        return best_para[: max_chars - 3].rstrip() + "..."


class ResearchToolkit:
    """Stateful wrapper exposing `search_docs`, `read_doc`, and `write_summary`.

    Recording tool calls and the final submitted summary lets both the single
    ReAct agent and the multi-agent pipeline share the exact same tool surface
    and makes run diagnostics auditable after the benchmark finishes.
    """

    def __init__(self, store: LocalDocumentStore) -> None:
        self.store = store
        self.final_summary: str | None = None
        self.docs_read: list[str] = []
        self.tool_trace: list[dict[str, Any]] = []

    def search_docs(self, query: str) -> str:
        hits = self.store.search_docs(query, top_k=5)
        self.tool_trace.append({"tool": "search_docs", "query": query, "hits": len(hits)})
        lines = [f"Search results for '{query}':"]
        for hit in hits:
            lines.append(f"- {hit.filename} (score={hit.score}): {hit.snippet}")
        return "\n".join(lines)

    def read_doc(self, filename: str) -> str:
        content = self.store.read_doc(filename)
        is_error = content.startswith("ERROR:")
        if not is_error:
            clean = Path(filename).name
            if clean not in self.docs_read:
                self.docs_read.append(clean)
        self.tool_trace.append({"tool": "read_doc", "filename": filename, "ok": not is_error})
        return content

    def write_summary(self, summary: str) -> str:
        self.final_summary = summary.strip()
        self.tool_trace.append(
            {"tool": "write_summary", "chars": len(self.final_summary)}
        )
        return "Summary saved successfully."

    @staticmethod
    def ollama_tool_schemas() -> list[dict[str, Any]]:
        """OpenAI/Ollama-compatible tool schemas for Version A's ReAct loop."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_docs",
                    "description": "Search the 5 local .txt source files by keyword query and return ranked filenames and snippets.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Keywords describing the aspect of the topic to look up.",
                            }
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_doc",
                    "description": "Read the full contents of one local .txt source file by exact filename.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filename": {
                                "type": "string",
                                "description": "Exact .txt filename returned by search_docs.",
                            }
                        },
                        "required": ["filename"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_summary",
                    "description": "Submit the final cited research summary. Every factual claim must cite its source as [filename.txt].",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "summary": {
                                "type": "string",
                                "description": "The complete cited research summary in markdown or plain text.",
                            }
                        },
                        "required": ["summary"],
                    },
                },
            },
        ]
