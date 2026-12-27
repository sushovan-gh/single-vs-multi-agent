"""Minimal Ollama chat client with token and call-count accounting.

Using direct HTTP calls to Ollama's /api/chat endpoint instead of a heavier
wrapper gives exact access to Ollama's native `eval_count` and
`prompt_eval_count` fields, deterministic timeout handling, and clean mocking
in unit tests.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


@dataclass
class LLMResponse:
    """Single chat completion result with Ollama token accounting."""

    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    eval_count: int = 0
    prompt_eval_count: int = 0
    latency_s: float = 0.0
    done_reason: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class UsageTracker:
    """Accumulates per-run LLM calls and generated token counts."""

    llm_calls: int = 0
    eval_tokens: int = 0
    prompt_tokens: int = 0
    llm_latency_s: float = 0.0

    def record(self, response: LLMResponse) -> None:
        self.llm_calls += 1
        self.eval_tokens += response.eval_count
        self.prompt_tokens += response.prompt_eval_count
        self.llm_latency_s += response.latency_s


class ChatClient(Protocol):
    """Protocol implemented by OllamaClient and mock clients in tests."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        num_predict: int | None = None,
        num_ctx: int | None = None,
        format_json: bool = False,
    ) -> LLMResponse: ...


class OllamaClient:
    """Synchronous HTTP client for a local Ollama server."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        default_model: str = "qwen2.5:7b-instruct",
        default_num_ctx: int = 6144,
        default_temperature: float = 0.2,
        timeout_s: float = 600.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.default_num_ctx = default_num_ctx
        self.default_temperature = default_temperature
        self.timeout_s = timeout_s
        self._client = httpx.Client(timeout=httpx.Timeout(timeout_s, connect=30.0))

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OllamaClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        num_predict: int | None = None,
        num_ctx: int | None = None,
        format_json: bool = False,
    ) -> LLMResponse:
        """Send a non-streaming /api/chat request and return parsed usage."""
        options: dict[str, Any] = {
            "temperature": self.default_temperature if temperature is None else temperature,
            "num_ctx": self.default_num_ctx if num_ctx is None else num_ctx,
        }
        if num_predict is not None:
            options["num_predict"] = num_predict

        payload: dict[str, Any] = {
            "model": model or self.default_model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if tools:
            payload["tools"] = tools
        if format_json:
            payload["format"] = "json"

        start = time.perf_counter()
        resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
        resp.raise_for_status()
        elapsed = time.perf_counter() - start
        data = resp.json()

        message = data.get("message", {}) or {}
        content = (message.get("content") or "").strip()
        tool_calls = message.get("tool_calls") or []

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            eval_count=int(data.get("eval_count") or 0),
            prompt_eval_count=int(data.get("prompt_eval_count") or 0),
            latency_s=elapsed,
            done_reason=str(data.get("done_reason") or ""),
            raw=data,
        )
