"""Unit tests for the deterministic SQLite operations store."""

from __future__ import annotations

import pytest

from agent_loop.domain.store import OpsStore


def test_store_seeds_expected_records() -> None:
    store = OpsStore(":memory:")
    orders = store.search_records("orders", "ORD-", limit=25)
    assert len(orders) == 25

    policies = store.search_records("policies", "POL-", limit=20)
    assert len(policies) == 8

    incidents = store.search_records("incidents", "INC-", limit=20)
    assert len(incidents) == 8
    store.close()


def test_order_detail_includes_inventory_and_incidents() -> None:
    store = OpsStore(":memory:")
    detail = store.get_record_detail("orders", "ORD-1001")
    assert detail is not None
    assert detail["total_value_usd"] == 6400.0
    assert detail["fraud_score"] == 0.91
    assert len(detail["sku_inventory_by_warehouse"]) == 3
    assert detail["linked_incidents"][0]["incident_id"] == "INC-507"
    assert store.get_record_detail("orders", "ORD-9999") is None
    store.close()


def test_verify_constraints_cover_all_ops_rules() -> None:
    store = OpsStore(":memory:")

    # Fraud reject (>= 0.80)
    fraud = store.verify_constraint("ORD-1001", "fraud_threshold")
    assert fraud["passed"] is False
    assert fraud["policy_action"] == "reject"

    # Stock shortfall with reallocation candidate
    stock = store.verify_constraint("ORD-1006", "stock_availability")
    assert stock["passed"] is False
    assert stock["shortfall"] == 6
    assert any(c["warehouse_id"] == "WH-WEST" for c in stock["reallocation_candidates"])

    # Refund override via open P1 incident
    refund = store.verify_constraint("ORD-1018", "refund_eligibility")
    assert refund["passed"] is True
    assert refund["open_p1_incidents"] == ["INC-505"]

    # Margin below 15%
    margin = store.verify_constraint("ORD-1021", "margin_check")
    assert margin["passed"] is False
    assert margin["policy_action"] == "escalate"

    # Missing order
    missing = store.verify_constraint("ORD-9999", "fraud_threshold")
    assert missing["status"] == "NOT_FOUND"
    store.close()


def test_submit_structured_report_persists_and_validates() -> None:
    store = OpsStore(":memory:")
    saved = store.submit_structured_report(
        task_id="T01",
        order_id="ORD-1001",
        verdict="reject",
        confidence=0.98,
        recommended_action="Block shipment and notify fraud ops.",
        evidence_ids=["ORD-1001", "POL-FRAUD-01", "INC-507"],
        total_impact_usd=6400.0,
    )
    assert saved["persisted"] is True
    reports = store.list_reports()
    assert len(reports) == 1
    assert reports[0]["evidence_ids"] == ["ORD-1001", "POL-FRAUD-01", "INC-507"]

    with pytest.raises(ValueError, match="Invalid verdict"):
        store.submit_structured_report(
            task_id="T01",
            order_id="ORD-1001",
            verdict="unknown_verdict",
            confidence=0.9,
            recommended_action="n/a",
            evidence_ids=["ORD-1001"],
            total_impact_usd=0.0,
        )
    store.close()
