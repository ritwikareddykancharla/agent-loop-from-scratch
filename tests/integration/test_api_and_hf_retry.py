"""Integration tests for FastAPI inspection endpoints and HFRouterClient exponential backoff retries."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from agent_loop.api.app import create_app
from agent_loop.core.llm_client import HFRouterClient, LLMProviderError


def test_fastapi_health_results_traces_and_offline_run() -> None:
    app = create_app()
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    idx = client.get("/")
    assert idx.status_code == 200
    assert "agent-loop-from-scratch" in idx.text

    res = client.get("/api/results")
    assert res.status_code == 200
    assert "summary" in res.json()

    tr = client.get("/api/traces")
    assert tr.status_code == 200
    assert "traces" in tr.json()

    # Execute an offline demo run through the real MCP server with 2x transient fault injection
    run_resp = client.post(
        "/api/runs",
        json={
            "task_id": "API-DEMO",
            "order_id": "ORD-1006",
            "inject_transient_fault": True,
            "use_live_llm": False,
        },
    )
    assert run_resp.status_code == 200
    body = run_resp.json()
    assert body["run"]["completed"] is True
    assert body["run"]["valid_schema"] is True
    assert body["run"]["tool_retries"] == 2
    assert len(body["fault_events"]) == 2


@pytest.mark.asyncio
async def test_hf_router_client_retries_429_and_503_with_backoff() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, text="rate limited", headers={"retry-after": "0.01"})
        if attempts == 2:
            return httpx.Response(503, text="upstream busy")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"ok": true}'},
                    }
                ],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 10,
                    "total_tokens": 60,
                    "cost": 0.000042,
                },
            },
        )

    client = HFRouterClient(
        model="Qwen/Qwen2.5-72B-Instruct",
        api_key="test-token-offline",
        max_retries=3,
        base_delay_s=0.005,
        max_delay_s=0.02,
    )
    await client.aclose()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        resp = await client.complete(messages=[{"role": "user", "content": "ping"}])
    finally:
        await client.aclose()

    assert attempts == 3
    assert resp.retries == 2
    assert resp.usage.cost_usd == 0.000042
    assert json.loads(resp.content or "{}") == {"ok": True}


@pytest.mark.asyncio
async def test_hf_router_client_raises_after_exhausting_retries() -> None:
    def always_500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal error")

    client = HFRouterClient(
        model="Qwen/Qwen2.5-72B-Instruct",
        api_key="test-token-offline",
        max_retries=2,
        base_delay_s=0.001,
        max_delay_s=0.005,
    )
    await client.aclose()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(always_500))
    try:
        with pytest.raises(LLMProviderError) as exc_info:
            await client.complete(messages=[{"role": "user", "content": "ping"}])
        assert exc_info.value.status_code == 500
        assert exc_info.value.retries == 2
    finally:
        await client.aclose()
