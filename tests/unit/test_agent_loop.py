"""Offline unit tests for ScratchAgentLoop & BaselineAgentLoop using deterministic scripted turns over real MCP."""

from __future__ import annotations

import json

import pytest

from agent_loop.core import (
    BaselineAgentLoop,
    LLMResponse,
    LoopConfig,
    LoopState,
    ScratchAgentLoop,
    ScriptedLLMProvider,
    ToolCallRequest,
    UsageMetrics,
)
from agent_loop.mcp_client import MCPToolBridge
from agent_loop.mcp_server import FaultInjector, FaultRule, create_ops_mcp_server


def _resp(
    *,
    content: str | None = None,
    tool_calls: list[ToolCallRequest] | None = None,
    tokens: int = 100,
) -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=tool_calls or [],
        finish_reason="tool_calls" if tool_calls else "stop",
        usage=UsageMetrics(prompt_tokens=tokens - 20, completion_tokens=20, total_tokens=tokens, cost_usd=0.0001),
        latency_ms=5.0,
    )


def _valid_report_json(order_id: str = "ORD-1001", verdict: str = "reject", impact: float = 6400.0) -> str:
    return json.dumps(
        {
            "order_id": order_id,
            "verdict": verdict,
            "root_cause": "Verified via SQLite MCP tools.",
            "recommended_action": "Execute policy-mandated workflow.",
            "total_impact_usd": impact,
            "evidence_ids": [order_id, "POL-FRAUD-01"],
            "confidence": 0.96,
        }
    )


@pytest.mark.asyncio
async def test_scratch_loop_recovers_from_transient_tool_errors() -> None:
    injector = FaultInjector(
        rules=[FaultRule(tool_name="get_record_detail", fault_type="transient_error", fail_first_n=2)]
    )
    server, _, _ = create_ops_mcp_server(fault_injector=injector)

    provider = ScriptedLLMProvider(
        turns=[
            _resp(
                tool_calls=[
                    ToolCallRequest("c1", "get_record_detail", '{"entity": "orders", "record_id": "ORD-1001"}')
                ]
            ),
            _resp(content=_valid_report_json()),
        ]
    )

    async with MCPToolBridge(server=server) as bridge:
        loop = ScratchAgentLoop(
            provider,
            bridge,
            LoopConfig(max_steps=6, max_tool_retries=2, tool_retry_base_delay_s=0.001),
        )
        res = await loop.run("T-RETRY", "Investigate ORD-1001")

    assert res.completed is True
    assert res.final_state == LoopState.FINALIZE
    assert res.tool_retries == 2
    assert res.report is not None and res.report.verdict == "reject"
    assert any(ev["event_type"] == "tool_retry_backoff" for ev in res.trace)


@pytest.mark.asyncio
async def test_baseline_fails_on_transient_tool_error() -> None:
    injector = FaultInjector(
        rules=[FaultRule(tool_name="get_record_detail", fault_type="transient_error", fail_first_n=2)]
    )
    server, _, _ = create_ops_mcp_server(fault_injector=injector)
    provider = ScriptedLLMProvider(
        turns=[
            _resp(
                tool_calls=[
                    ToolCallRequest("c1", "get_record_detail", '{"entity": "orders", "record_id": "ORD-1001"}')
                ]
            ),
        ]
    )

    async with MCPToolBridge(server=server) as bridge:
        baseline = BaselineAgentLoop(provider, bridge)
        res = await baseline.run("T-RETRY-BASE", "Investigate ORD-1001")

    assert res.completed is False
    assert res.final_state == LoopState.FAILED
    assert res.tool_retries == 0
    assert "TRANSIENT_503" in (res.error or "")


@pytest.mark.asyncio
async def test_scratch_loop_repairs_pydantic_schema_and_malformed_tool_args() -> None:
    server, _, _ = create_ops_mcp_server()
    provider = ScriptedLLMProvider(
        turns=[
            # Turn 1: malformed truncated tool JSON
            _resp(tool_calls=[ToolCallRequest("c1", "get_record_detail", '{"entity": "orders"')]),
            # Turn 2: repaired valid tool call
            _resp(
                tool_calls=[
                    ToolCallRequest("c2", "get_record_detail", '{"entity": "orders", "record_id": "ORD-1001"}')
                ]
            ),
            # Turn 3: invalid final output (missing fields + plain prose)
            _resp(content="Order ORD-1001 looks fraudulent, please reject it."),
            # Turn 4: Pydantic repair turn returns strict FinalReport JSON
            _resp(content=_valid_report_json()),
        ]
    )

    async with MCPToolBridge(server=server) as bridge:
        loop = ScratchAgentLoop(provider, bridge, LoopConfig(max_steps=6, max_schema_repairs=2))
        res = await loop.run("T-REPAIR", "Investigate ORD-1001")

    assert res.completed is True
    assert res.valid_schema is True
    assert res.arg_repairs == 1
    assert res.schema_repairs == 1
    assert any(ev["state"] == "REPAIR" for ev in res.trace)


@pytest.mark.asyncio
async def test_scratch_loop_detects_cycle_and_forces_clean_escalation() -> None:
    injector = FaultInjector(
        rules=[FaultRule(tool_name="search_records", fault_type="loop_trap")]
    )
    server, _, _ = create_ops_mcp_server(fault_injector=injector)
    same_call = ToolCallRequest("c_loop", "search_records", '{"entity": "orders", "query": "ORD-1006"}')
    provider = ScriptedLLMProvider(
        turns=[
            _resp(tool_calls=[same_call]),
            _resp(tool_calls=[same_call]),  # triggers warn_redirect
            _resp(tool_calls=[same_call]),  # triggers halt + force_finalize
            _resp(content=_valid_report_json(order_id="ORD-1006", verdict="escalate", impact=25600.0)),
        ]
    )

    async with MCPToolBridge(server=server) as bridge:
        loop = ScratchAgentLoop(provider, bridge, LoopConfig(max_steps=8, cycle_warn_after=1, cycle_halt_after=2))
        res = await loop.run("T-CYCLE", "Check ORD-1006")

    assert res.completed is True
    assert res.cycle_detections == 2
    assert res.report is not None and res.report.verdict == "escalate"
    assert any(ev["event_type"] == "cycle_detected" for ev in res.trace)
    assert any(ev["event_type"] == "cycle_halted" for ev in res.trace)


@pytest.mark.asyncio
async def test_scratch_loop_respects_hard_max_steps() -> None:
    server, _, _ = create_ops_mcp_server()
    # Always emits distinct tool calls so cycle detector does not trigger, testing hard max_steps cap
    turns = [
        _resp(
            tool_calls=[
                ToolCallRequest(f"c{i}", "search_records", json.dumps({"entity": "orders", "query": f"ORD-100{i}"}))
            ]
        )
        for i in range(1, 5)
    ]
    turns.append(_resp(content=_valid_report_json()))
    provider = ScriptedLLMProvider(turns=turns)

    async with MCPToolBridge(server=server) as bridge:
        loop = ScratchAgentLoop(provider, bridge, LoopConfig(max_steps=3))
        res = await loop.run("T-CAP", "Investigate multiple orders")

    # Step 1: tool call, Step 2: tool call -> triggers force_finalize, Step 3: tool_choice=none -> fails or finalizes
    assert res.steps_used <= 3
    assert res.final_state in (LoopState.FINALIZE, LoopState.HALTED, LoopState.FAILED)
