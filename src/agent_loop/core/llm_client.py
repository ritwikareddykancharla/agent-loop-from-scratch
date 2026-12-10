"""Raw OpenAI-compatible HTTP client for Hugging Face Inference Router + offline deterministic provider."""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol

import httpx

from agent_loop.core.state import LLMResponse, ToolCallRequest, UsageMetrics

DEFAULT_HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"
DEFAULT_MODEL = "Qwen/Qwen2.5-72B-Instruct"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class LLMProvider(Protocol):
    """Minimal provider protocol so the agent loop has zero SDK lock-in."""

    model: str

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = "auto",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse: ...


class LLMProviderError(RuntimeError):
    """Raised when an LLM request fails after exhausting bounded retries."""

    def __init__(self, message: str, *, status_code: int | None = None, retries: int = 0) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retries = retries


class HFRouterClient:
    """Direct `httpx` client for Hugging Face Inference Router with bounded exponential backoff."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        base_url: str = DEFAULT_HF_ROUTER_URL,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        base_delay_s: float = 0.5,
        max_delay_s: float = 8.0,
    ) -> None:
        self.model = model
        self._api_key = api_key or os.environ.get("HF_TOKEN")
        if not self._api_key:
            raise ValueError("HF_TOKEN environment variable (or api_key argument) is required for live calls.")
        self.base_url = base_url
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.base_delay_s = base_delay_s
        self.max_delay_s = max_delay_s
        self._client = httpx.AsyncClient(timeout=timeout_s)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = "auto",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        retries = 0
        last_error: str = "Unknown error"
        last_status: int | None = None
        t0 = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._client.post(self.base_url, json=payload, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = f"Network error: {exc}"
                if attempt < self.max_retries:
                    retries += 1
                    delay = min(self.max_delay_s, self.base_delay_s * (2**attempt)) + random.uniform(0.0, 0.2)
                    await asyncio.sleep(delay)
                    continue
                raise LLMProviderError(last_error, retries=retries) from exc

            last_status = resp.status_code
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return self._parse_response(data, latency_ms=elapsed_ms, retries=retries)
                except (json.JSONDecodeError, ValueError, KeyError, IndexError, TypeError) as exc:
                    raise LLMProviderError(
                        f"Malformed 200 JSON payload from provider: {exc}",
                        status_code=200,
                        retries=retries,
                    ) from exc

            last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                retries += 1
                delay = self._retry_delay(resp.headers.get("retry-after"), attempt)
                await asyncio.sleep(delay)
                continue

            raise LLMProviderError(last_error, status_code=last_status, retries=retries)

        raise LLMProviderError(last_error, status_code=last_status, retries=retries)

    def _retry_delay(self, retry_after: str | None, attempt: int) -> float:
        if retry_after:
            stripped = retry_after.strip()
            if stripped.replace(".", "", 1).isdigit():
                return max(0.0, min(self.max_delay_s, float(stripped)))
            try:
                dt = parsedate_to_datetime(stripped)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                delta = (dt - datetime.now(UTC)).total_seconds()
                if delta >= 0:
                    return min(self.max_delay_s, delta)
            except (TypeError, ValueError, OverflowError):
                pass
        return min(self.max_delay_s, self.base_delay_s * (2**attempt)) + random.uniform(0.0, 0.25)

    @staticmethod
    def _parse_response(data: dict[str, Any], *, latency_ms: float, retries: int) -> LLMResponse:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Provider response missing non-empty 'choices' array.")
        choice = choices[0]
        msg = choice.get("message") or {}
        raw_tcs = msg.get("tool_calls") or []
        tool_calls: list[ToolCallRequest] = []
        for idx, tc in enumerate(raw_tcs):
            fn = tc.get("function") or {}
            tool_calls.append(
                ToolCallRequest(
                    call_id=tc.get("id") or f"call_{idx}",
                    name=fn.get("name") or "",
                    raw_arguments=fn.get("arguments") or "{}",
                )
            )

        usage_raw = data.get("usage") or {}
        cost = usage_raw.get("cost")
        if cost is None:
            cost_details = usage_raw.get("cost_details") or {}
            cost = cost_details.get("upstream_inference_cost", 0.0)
        usage = UsageMetrics(
            prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
            completion_tokens=int(usage_raw.get("completion_tokens") or 0),
            total_tokens=int(usage_raw.get("total_tokens") or 0),
            cost_usd=float(cost or 0.0),
        )
        return LLMResponse(
            content=msg.get("content"),
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason"),
            usage=usage,
            latency_ms=round(latency_ms, 2),
            retries=retries,
            raw_message=msg,
        )


class ScriptedLLMProvider:
    """Deterministic offline provider for unit/integration tests and CI without HF_TOKEN."""

    def __init__(self, turns: list[LLMResponse], model: str = "scripted-offline") -> None:
        self.model = model
        self._turns = list(turns)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = "auto",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "tools": tools,
                "tool_choice": tool_choice,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if not self._turns:
            raise LLMProviderError("ScriptedLLMProvider ran out of scripted turns.")
        return self._turns.pop(0)
