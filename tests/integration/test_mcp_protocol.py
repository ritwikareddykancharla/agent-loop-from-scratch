"""Integration tests exercising the REAL MCP protocol over both in-memory streams and stdio subprocess."""

from __future__ import annotations

import json

import pytest

from agent_loop.mcp_client import MCPToolBridge
from agent_loop.mcp_server import create_ops_mcp_server


@pytest.mark.asyncio
async def test_real_mcp_in_memory_discovers_and_calls_all_six_tools() -> None:
    server, store, _ = create_ops_mcp_server()
    async with MCPToolBridge(server=server) as bridge:
        tool_names = set(bridge.tools.keys())
        assert tool_names == {
            "search_records",
            "get_record_detail",
            "check_policy",
            "calculate_metric",
            "verify_constraint",
            "submit_structured_report",
        }
        assert len(bridge.openai_tools()) == 6

        r1 = await bridge.call_tool("search_records", {"entity": "orders", "query": "ORD-1006"})
        assert r1.ok and r1.parsed_json["count"] == 1

        r2 = await bridge.call_tool("get_record_detail", {"entity": "orders", "record_id": "ORD-1006"})
        assert r2.ok and r2.parsed_json["record"]["sku"] == "SKU-GPU-4090"

        r3 = await bridge.call_tool("check_policy", {"policy_code": "POL-FRAUD-01", "value": 0.91})
        assert r3.ok and r3.parsed_json["policy"]["threshold_triggered"] is True

        r4 = await bridge.call_tool("calculate_metric", {"operation": "margin", "values": [450.0, 420.0]})
        assert r4.ok and abs(r4.parsed_json["result"] - 0.0667) < 0.001

        r5 = await bridge.call_tool("verify_constraint", {"order_id": "ORD-1006", "constraint_type": "stock_availability"})
        assert r5.ok and r5.parsed_json["shortfall"] == 6

        r6 = await bridge.call_tool(
            "submit_structured_report",
            {
                "task_id": "INT-01",
                "order_id": "ORD-1006",
                "verdict": "reallocate",
                "confidence": 0.95,
                "recommended_action": "Reallocate 8 units from WH-WEST.",
                "evidence_ids": ["ORD-1006", "POL-STOCK-01", "WH-WEST"],
                "total_impact_usd": 25600.0,
            },
        )
        assert r6.ok and r6.parsed_json["persisted"] is True
        assert len(store.list_reports()) == 1


@pytest.mark.asyncio
async def test_real_mcp_stdio_subprocess_roundtrip() -> None:
    """Spawns `python -m agent_loop.mcp_server` as a real OS subprocess and calls tools over JSON-RPC stdio."""
    async with MCPToolBridge.for_stdio_subprocess() as bridge:
        assert len(bridge.tools) == 6
        res = await bridge.call_tool("verify_constraint", {"order_id": "ORD-1001", "constraint_type": "fraud_threshold"})
        assert res.ok is True
        data = json.loads(res.content_text)
        assert data["policy_action"] == "reject"
        assert data["fraud_score"] == 0.91
