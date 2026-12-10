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
    # Verify tool_choice="none" was actually sent with tools present on force_finalize turn
    assert provider.calls[-1]["tool_choice"] == "none"
    assert provider.calls[-1]["tools"] is not None


@pytest.mark.asyncio
async def test_retry_exhaustion_does_not_trigger_cycle_detector() -> None:
    # First 3 calls fail with TRANSIENT_503: step 1 exhausts 1 retry (2 failures),
    # step 2 retries again (1 retry succeeds on 4th total call) -> must NOT trigger cycle_detected.
    injector = FaultInjector(
        rules=[FaultRule(tool_name="get_record_detail", fault_type="transient_error", fail_first_n=3)]
    )
    server, _, _ = create_ops_mcp_server(fault_injector=injector)
    call = ToolCallRequest("c1", "get_record_detail", '{"entity": "orders", "record_id": "ORD-1001"}')
    provider = ScriptedLLMProvider(
        turns=[
            _resp(tool_calls=[call]),
            _resp(tool_calls=[ToolCallRequest("c2", "get_record_detail", '{"entity": "orders", "record_id": "ORD-1001"}')]),
            _resp(content=_valid_report_json()),
        ]
    )

    async with MCPToolBridge(server=server) as bridge:
        loop = ScratchAgentLoop(
            provider,
            bridge,
            LoopConfig(max_steps=6, max_tool_retries=1, tool_retry_base_delay_s=0.001),
        )
        res = await loop.run("T-RETRY-NOCYCLE", "Investigate ORD-1001")

    assert res.completed is True
    assert res.cycle_detections == 0
    assert res.tool_retries == 2


@pytest.mark.asyncio
async def test_cycle_halt_breaks_remaining_calls_in_batch() -> None:
    injector = FaultInjector(rules=[FaultRule(tool_name="search_records", fault_type="loop_trap")])
    server, _, _ = create_ops_mcp_server(fault_injector=injector)
    same = ToolCallRequest("c_loop", "search_records", '{"entity": "orders", "query": "ORD-1006"}')
    trailing = ToolCallRequest("c_trailing", "get_record_detail", '{"entity": "orders", "record_id": "ORD-1006"}')
    provider = ScriptedLLMProvider(
        turns=[
            _resp(tool_calls=[same]),
            _resp(tool_calls=[same]),  # warn_redirect
            _resp(tool_calls=[same, trailing]),  # halt must skip trailing!
            _resp(content=_valid_report_json(order_id="ORD-1006", verdict="escalate", impact=25600.0)),
        ]
    )

    async with MCPToolBridge(server=server) as bridge:
        loop = ScratchAgentLoop(provider, bridge, LoopConfig(max_steps=8, cycle_warn_after=1, cycle_halt_after=2))
        res = await loop.run("T-BATCH-HALT", "Check ORD-1006")

    assert res.completed is True
    assert res.tool_calls == 1  # only step 1 actually hit MCP; trailing was skipped
    assert provider.calls[-1]["tool_choice"] == "none"
    assert not any(
        ev["event_type"] == "tool_observation" and ev["details"].get("tool") == "get_record_detail"
        for ev in res.trace
    )


@pytest.mark.asyncio
async def test_mutating_tool_not_blindly_retried_by_default() -> None:
    injector = FaultInjector(
        rules=[FaultRule(tool_name="submit_structured_report", fault_type="transient_error", fail_first_n=2)]
    )
    server, _, _ = create_ops_mcp_server(fault_injector=injector)
    args = json.dumps(
        {
            "task_id": "T-MUT",
            "order_id": "ORD-1001",
            "verdict": "reject",
            "confidence": 0.9,
            "recommended_action": "Reject order.",
            "evidence_ids": ["ORD-1001"],
            "total_impact_usd": 6400.0,
        }
    )
    provider = ScriptedLLMProvider(
        turns=[
            _resp(tool_calls=[ToolCallRequest("c1", "submit_structured_report", args)]),
            _resp(content=_valid_report_json()),
        ]
    )

    async with MCPToolBridge(server=server) as bridge:
        loop = ScratchAgentLoop(
            provider,
            bridge,
            LoopConfig(max_steps=6, max_tool_retries=2, tool_retry_base_delay_s=0.001, retry_mutating_tools=False),
        )
        res = await loop.run("T-MUT", "Submit report")

    assert res.completed is True
    assert res.tool_retries == 0
    assert len(injector.triggered_events) == 1


@pytest.mark.asyncio
async def test_repair_turn_failures_and_errors_are_ledgered() -> None:
    server, _, _ = create_ops_mcp_server()
    provider = ScriptedLLMProvider(
        turns=[
            _resp(content="not valid json"),
            _resp(content="still not valid json"),
            _resp(content=_valid_report_json()),
        ]
    )
    async with MCPToolBridge(server=server) as bridge:
        loop = ScratchAgentLoop(provider, bridge, LoopConfig(max_steps=4, max_schema_repairs=2))
        res = await loop.run("T-REP-LEDGER", "Investigate ORD-1001")

    assert res.completed is True
    assert res.schema_repairs == 2
    assert any(ev["event_type"] == "schema_repair_failed" for ev in res.trace)

    # Also verify repair_llm_error is recorded when provider raises during REPAIR
    provider_err = ScriptedLLMProvider(turns=[_resp(content="not valid json")])  # runs out of turns on repair -> LLMProviderError
    async with MCPToolBridge(server=server) as bridge:
        loop = ScratchAgentLoop(provider_err, bridge, LoopConfig(max_steps=4, max_schema_repairs=1))
        res_err = await loop.run("T-REP-ERR", "Investigate ORD-1001")

    assert res_err.final_state == LoopState.FAILED
    assert any(ev["event_type"] == "repair_llm_error" for ev in res_err.trace)


@pytest.mark.asyncio
async def test_mcp_bridge_timeout_and_protocol_error_classification() -> None:
    import asyncio
    from unittest.mock import AsyncMock

    server, _, _ = create_ops_mcp_server()
    async with MCPToolBridge(server=server, tool_timeout_s=0.02) as bridge:
        async def slow_call(*args: object, **kwargs: object) -> object:
            await asyncio.sleep(0.2)
            return None

        bridge._session.call_tool = slow_call  # type: ignore[union-attr,method-assign]
        timeout_res = await bridge.call_tool("get_record_detail", {"entity": "orders", "record_id": "ORD-1001"})
        assert timeout_res.ok is False
        assert timeout_res.error_code == "MCP_TOOL_TIMEOUT"
        assert timeout_res.is_retryable is True

        bridge._session.call_tool = AsyncMock(side_effect=ValueError("invalid rpc payload"))  # type: ignore[union-attr,method-assign]
        proto_res = await bridge.call_tool("get_record_detail", {"entity": "orders", "record_id": "ORD-1001"})
        assert proto_res.ok is False
        assert proto_res.error_code == "MCP_PROTOCOL_ERROR"
        assert proto_res.is_retryable is False
