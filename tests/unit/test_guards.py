"""Unit tests for runtime guards: cycle detector, tool arg validation, Pydantic extraction."""

from __future__ import annotations

import json

from agent_loop.core.guards import CycleDetector, validate_final_report, validate_tool_arguments


def test_cycle_detector_warns_then_halts_on_identical_calls() -> None:
    det = CycleDetector(warn_after=1, halt_after=2)
    d1 = det.check_and_record("search_records", {"entity": "orders", "query": "ORD-1001"})
    d2 = det.check_and_record("search_records", {"query": "ORD-1001", "entity": "orders"})
    d3 = det.check_and_record("search_records", {"entity": "orders", "query": "ORD-1001"})

    assert d1.action == "allow"
    assert d2.action == "warn_redirect"
    assert d3.action == "halt"
    assert d1.fingerprint == d2.fingerprint == d3.fingerprint

    # Different args are allowed
    d4 = det.check_and_record("search_records", {"entity": "orders", "query": "ORD-1002"})
    assert d4.action == "allow"


def test_validate_tool_arguments_coerces_and_rejects_malformed() -> None:
    schema = {
        "type": "object",
        "properties": {
            "entity": {"type": "string"},
            "query": {"type": "string"},
            "limit": {"type": "integer"},
        },
        "required": ["entity", "query"],
    }

    # Stringified integer coerced safely
    args, err, coerced = validate_tool_arguments('{"entity": "orders", "query": "ORD", "limit": "5"}', schema)
    assert err is None
    assert coerced is True
    assert args == {"entity": "orders", "query": "ORD", "limit": 5}

    # Missing required field rejected
    args2, err2, _ = validate_tool_arguments('{"entity": "orders"}', schema)
    assert args2 is None
    assert err2 is not None and "Missing required" in err2

    # Truncated JSON rejected cleanly
    args3, err3, _ = validate_tool_arguments('{"entity": "orders", "query": "ORD-1001"', schema)
    assert args3 is None
    assert err3 is not None and "Malformed JSON" in err3


def test_validate_final_report_extracts_fenced_and_enforces_pydantic() -> None:
    payload = {
        "order_id": "ORD-1001",
        "verdict": "reject",
        "root_cause": "Fraud score 0.91 exceeds POL-FRAUD-01 threshold 0.80.",
        "recommended_action": "Reject order and block billing card.",
        "total_impact_usd": 6400.0,
        "evidence_ids": ["ORD-1001", "POL-FRAUD-01"],
        "confidence": 0.97,
    }
    fenced = f"Here is my analysis:\n```json\n{json.dumps(payload)}\n```"
    report, err = validate_final_report(fenced)
    assert err is None
    assert report is not None
    assert report.verdict == "reject"

    # Extra forbidden key rejected by strict Pydantic ConfigDict(extra="forbid")
    bad = dict(payload, extra_field="unexpected")
    report2, err2 = validate_final_report(json.dumps(bad))
    assert report2 is None
    assert err2 is not None and "extra_field" in err2

    # Invalid confidence > 1.0 rejected
    bad_conf = dict(payload, confidence=1.5)
    report3, err3 = validate_final_report(json.dumps(bad_conf))
    assert report3 is None
    assert err3 is not None and "confidence" in err3
