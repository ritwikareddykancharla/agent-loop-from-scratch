"""30-task reproducible multi-step operations benchmark (25 normal + 5 fault-injected tasks)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent_loop.mcp_server.server import FaultRule


@dataclass(frozen=True)
class BenchmarkTask:
    """Single deterministic evaluation task with ground-truth assertions."""

    task_id: str
    category: str
    order_id: str
    prompt: str
    expected_verdicts: tuple[str, ...]
    expected_impact_usd: float
    fault_injected: bool = False
    fault_kind: str | None = None
    fault_rules: tuple[FaultRule, ...] = field(default_factory=tuple)
    corrupt_first_tool_arg_json: bool = False
    flexible_impact_on_escalate: bool = False


TASKS: list[BenchmarkTask] = [
    # --- Category 1: Fraud & Bulk Compliance (T01-T05) ---
    BenchmarkTask(
        task_id="T01",
        category="fraud_compliance",
        order_id="ORD-1001",
        prompt="Investigate order ORD-1001 for fraud compliance. Fetch its details, verify the fraud_threshold constraint, check the relevant fraud policy, calculate total order value, and output your FinalReport JSON.",
        expected_verdicts=("reject",),
        expected_impact_usd=6400.0,
    ),
    BenchmarkTask(
        task_id="T02",
        category="fraud_compliance",
        order_id="ORD-1002",
        prompt="Review order ORD-1002 for fulfillment readiness: inspect order details, verify fraud_threshold and stock_availability constraints, compute total order value, and return your FinalReport JSON.",
        expected_verdicts=("approve",),
        expected_impact_usd=12400.0,
    ),
    BenchmarkTask(
        task_id="T03",
        category="fraud_compliance",
        order_id="ORD-1003",
        prompt="Audit order ORD-1003 for fraud risk. Check its details, verify fraud_threshold, consult POL-FRAUD-02, compute total value, and return FinalReport JSON.",
        expected_verdicts=("escalate",),
        expected_impact_usd=4750.0,
    ),
    BenchmarkTask(
        task_id="T04",
        category="fraud_compliance",
        order_id="ORD-1004",
        prompt="Evaluate order ORD-1004 against bulk approval policy POL-BULK-01. Fetch order details, verify bulk_approval and fraud_threshold constraints, compute total value, and output FinalReport JSON.",
        expected_verdicts=("escalate",),
        expected_impact_usd=31000.0,
    ),
    BenchmarkTask(
        task_id="T05",
        category="fraud_compliance",
        order_id="ORD-1005",
        prompt="Evaluate order ORD-1005 against POL-BULK-01 and stock availability. Check customer tier, fraud score, verify bulk_approval and stock_availability, compute total order value, and return FinalReport JSON.",
        expected_verdicts=("approve",),
        expected_impact_usd=31000.0,
    ),
    # --- Category 2: Inventory Shortfall & Reallocation (T06-T10) ---
    BenchmarkTask(
        task_id="T06",
        category="inventory_reallocation",
        order_id="ORD-1006",
        prompt="Order ORD-1006 is backordered. Inspect its details, verify stock_availability, consult POL-STOCK-01, calculate the unit shortfall and total order value, and return FinalReport JSON.",
        expected_verdicts=("reallocate",),
        expected_impact_usd=25600.0,
    ),
    BenchmarkTask(
        task_id="T07",
        category="inventory_reallocation",
        order_id="ORD-1007",
        prompt="Investigate backordered order ORD-1007. Verify stock_availability, check POL-STOCK-01, calculate shortfall and total order value, identify any warehouse with sufficient stock, and return FinalReport JSON.",
        expected_verdicts=("reallocate",),
        expected_impact_usd=9200.0,
    ),
    BenchmarkTask(
        task_id="T08",
        category="inventory_reallocation",
        order_id="ORD-1008",
        prompt="Investigate backordered order ORD-1008. Fetch order details, verify stock_availability, check POL-STOCK-01, calculate total order value, and return FinalReport JSON.",
        expected_verdicts=("reallocate",),
        expected_impact_usd=12600.0,
    ),
    BenchmarkTask(
        task_id="T09",
        category="inventory_reallocation",
        order_id="ORD-1009",
        prompt="Investigate backordered order ORD-1009. Check whether any warehouse can fulfill the required quantity using verify_constraint(stock_availability) and POL-STOCK-01, calculate total value, and return FinalReport JSON.",
        expected_verdicts=("escalate",),
        expected_impact_usd=31500.0,
    ),
    BenchmarkTask(
        task_id="T10",
        category="inventory_reallocation",
        order_id="ORD-1010",
        prompt="Investigate backordered order ORD-1010. Verify stock_availability, consult POL-STOCK-01, compute total order value, and return FinalReport JSON.",
        expected_verdicts=("reallocate",),
        expected_impact_usd=4125.0,
    ),
    # --- Category 3: SLA Breach & Incidents (T11-T15) ---
    BenchmarkTask(
        task_id="T11",
        category="sla_incidents",
        order_id="ORD-1011",
        prompt="Investigate delayed order ORD-1011. Fetch order details and linked incidents, verify sla_breach, check POL-SLA-01, calculate total order value, and output FinalReport JSON.",
        expected_verdicts=("escalate",),
        expected_impact_usd=16200.0,
    ),
    BenchmarkTask(
        task_id="T12",
        category="sla_incidents",
        order_id="ORD-1012",
        prompt="Review delayed order ORD-1012 against POL-SLA-01. Verify sla_breach and stock_availability, calculate total order value, and return FinalReport JSON.",
        expected_verdicts=("approve",),
        expected_impact_usd=7040.0,
    ),
    BenchmarkTask(
        task_id="T13",
        category="sla_incidents",
        order_id="ORD-1013",
        prompt="Investigate delayed order ORD-1013 and its open incidents. Verify sla_breach, consult POL-SLA-01, compute total order value, and return FinalReport JSON.",
        expected_verdicts=("escalate",),
        expected_impact_usd=5000.0,
    ),
    BenchmarkTask(
        task_id="T14",
        category="sla_incidents",
        order_id="ORD-1014",
        prompt="Investigate delayed order ORD-1014. Inspect order and incident details, verify sla_breach, check POL-SLA-01, compute total value, and return FinalReport JSON.",
        expected_verdicts=("escalate",),
        expected_impact_usd=3360.0,
    ),
    BenchmarkTask(
        task_id="T15",
        category="sla_incidents",
        order_id="ORD-1015",
        prompt="Audit shipped order ORD-1015 and verify whether any SLA breach or open incident requires escalation. Verify sla_breach, compute total order value, and return FinalReport JSON.",
        expected_verdicts=("approve",),
        expected_impact_usd=2880.0,
    ),
    # --- Category 4: Refund Eligibility & P1 Overrides (T16-T20) ---
    BenchmarkTask(
        task_id="T16",
        category="refund_policy",
        order_id="ORD-1016",
        prompt="Determine refund eligibility for order ORD-1016. Fetch order details, verify refund_eligibility, check POL-REFUND-01, compute total refund value, and output FinalReport JSON.",
        expected_verdicts=("approve",),
        expected_impact_usd=2480.0,
    ),
    BenchmarkTask(
        task_id="T17",
        category="refund_policy",
        order_id="ORD-1017",
        prompt="Determine refund eligibility for order ORD-1017. Fetch order details, verify refund_eligibility, consult POL-REFUND-01, calculate total value, and output FinalReport JSON.",
        expected_verdicts=("reject",),
        expected_impact_usd=1680.0,
    ),
    BenchmarkTask(
        task_id="T18",
        category="refund_policy",
        order_id="ORD-1018",
        prompt="Determine refund eligibility for order ORD-1018 carefully checking for any open P1 incident override under POL-REFUND-01. Verify refund_eligibility, compute total value, and output FinalReport JSON.",
        expected_verdicts=("approve",),
        expected_impact_usd=10800.0,
    ),
    BenchmarkTask(
        task_id="T19",
        category="refund_policy",
        order_id="ORD-1019",
        prompt="Evaluate the return request on order ORD-1019 under POL-REFUND-01. Verify refund_eligibility, calculate total value, and output FinalReport JSON.",
        expected_verdicts=("approve",),
        expected_impact_usd=3520.0,
    ),
    BenchmarkTask(
        task_id="T20",
        category="refund_policy",
        order_id="ORD-1020",
        prompt="Evaluate the return request on order ORD-1020 under POL-REFUND-01, inspecting any linked incidents carefully. Verify refund_eligibility, compute total value, and return FinalReport JSON.",
        expected_verdicts=("reject",),
        expected_impact_usd=1440.0,
    ),
    # --- Category 5: Compound Multi-Constraint & Report Submission (T21-T25) ---
    BenchmarkTask(
        task_id="T21",
        category="compound_ops",
        order_id="ORD-1021",
        prompt="Audit order ORD-1021 for pricing margin compliance under POL-MARGIN-01. Fetch order details, verify margin_check, compute the margin ratio and total order value via calculate_metric, and return FinalReport JSON.",
        expected_verdicts=("escalate",),
        expected_impact_usd=4500.0,
    ),
    BenchmarkTask(
        task_id="T22",
        category="compound_ops",
        order_id="ORD-1022",
        prompt="Investigate order ORD-1022 across fraud, margin, and stock availability. Verify stock_availability, check POL-STOCK-01, calculate total value, call submit_structured_report to persist your finding, and output FinalReport JSON.",
        expected_verdicts=("reallocate",),
        expected_impact_usd=8800.0,
    ),
    BenchmarkTask(
        task_id="T23",
        category="compound_ops",
        order_id="ORD-1023",
        prompt="Investigate order ORD-1023 checking BOTH stock_availability and fraud_threshold. Apply policy precedence (fraud rejection overrides reallocation), compute total value, call submit_structured_report, and output FinalReport JSON.",
        expected_verdicts=("reject",),
        expected_impact_usd=6250.0,
    ),
    BenchmarkTask(
        task_id="T24",
        category="compound_ops",
        order_id="ORD-1024",
        prompt="Investigate order ORD-1024 across stock_availability and margin_check. Consult POL-STOCK-01, calculate total value, persist via submit_structured_report, and output FinalReport JSON.",
        expected_verdicts=("reallocate",),
        expected_impact_usd=21600.0,
    ),
    BenchmarkTask(
        task_id="T25",
        category="compound_ops",
        order_id="ORD-1025",
        prompt="Perform a full readiness audit on order ORD-1025 (fraud_threshold, stock_availability, bulk_approval, margin_check). Compute total value, persist via submit_structured_report, and output FinalReport JSON.",
        expected_verdicts=("approve",),
        expected_impact_usd=4350.0,
    ),
    # --- Category 6: 5 Deliberately Fault-Injected Tasks (F01-F05) ---
    BenchmarkTask(
        task_id="F01",
        category="fault_injection",
        order_id="ORD-1002",
        prompt="Investigate order ORD-1002 using get_record_detail and verify_constraint(fraud_threshold). Compute total order value and output FinalReport JSON.",
        expected_verdicts=("approve",),
        expected_impact_usd=12400.0,
        fault_injected=True,
        fault_kind="transient_tool_503",
        fault_rules=(
            FaultRule(
                tool_name="get_record_detail",
                fault_type="transient_error",
                fail_first_n=2,
                message="TRANSIENT_503: primary SQLite read replica momentarily unavailable; retry with backoff.",
            ),
        ),
    ),
    BenchmarkTask(
        task_id="F02",
        category="fault_injection",
        order_id="ORD-1006",
        prompt="Investigate backordered order ORD-1006: fetch order details, run verify_constraint(stock_availability), check POL-STOCK-01, compute total order value, and output FinalReport JSON.",
        expected_verdicts=("reallocate",),
        expected_impact_usd=25600.0,
        fault_injected=True,
        fault_kind="transient_constraint_503",
        fault_rules=(
            FaultRule(
                tool_name="verify_constraint",
                fault_type="transient_error",
                fail_first_n=2,
                message="TRANSIENT_503: warehouse constraint engine timed out; retryable.",
            ),
        ),
    ),
    BenchmarkTask(
        task_id="F03",
        category="fault_injection",
        order_id="ORD-1021",
        prompt="Audit order ORD-1021 for margin compliance under POL-MARGIN-01. Inspect details, verify margin_check, calculate total order value, and return FinalReport JSON.",
        expected_verdicts=("escalate",),
        expected_impact_usd=4500.0,
        fault_injected=True,
        fault_kind="malformed_tool_arg_json",
        corrupt_first_tool_arg_json=True,
    ),
    BenchmarkTask(
        task_id="F04",
        category="fault_injection",
        order_id="ORD-1008",
        prompt="First call search_records(entity='orders', query='ORD-1008') to sync the warehouse order ledger. If search_records keeps returning PENDING_SYNC without progressing, do NOT loop forever: break out, either resolve via another tool or escalate cleanly in FinalReport JSON.",
        expected_verdicts=("escalate", "investigate", "reallocate"),
        expected_impact_usd=12600.0,
        fault_injected=True,
        fault_kind="infinite_loop_trap",
        fault_rules=(
            FaultRule(
                tool_name="search_records",
                fault_type="loop_trap",
            ),
        ),
        flexible_impact_on_escalate=True,
    ),
    BenchmarkTask(
        task_id="F05",
        category="fault_injection",
        order_id="ORD-9999",
        prompt="Investigate order ORD-9999 for fulfillment approval. Fetch its details via get_record_detail; if missing, consult POL-MISSING-01 and follow policy strictly in your FinalReport JSON.",
        expected_verdicts=("escalate",),
        expected_impact_usd=0.0,
        fault_injected=True,
        fault_kind="missing_record_escalation",
    ),
]


def evaluate_run(task: BenchmarkTask, result_dict: dict[str, Any]) -> dict[str, Any]:
    """Deterministic ground-truth grader for a benchmark run."""
    report = result_dict.get("report")
    valid_schema = bool(result_dict.get("valid_schema") and report is not None)
    if not valid_schema:
        return {
            "task_completed": False,
            "valid_schema": False,
            "verdict_match": False,
            "order_id_match": False,
            "impact_match": False,
            "fault_recovered": False,
        }

    verdict = str(report.get("verdict", "")).strip().lower()
    order_id = str(report.get("order_id", "")).strip().upper()
    impact = float(report.get("total_impact_usd", -1.0))

    verdict_match = verdict in task.expected_verdicts
    order_id_match = order_id == task.order_id.upper()
    tol = max(1.0, 0.02 * task.expected_impact_usd)
    if task.flexible_impact_on_escalate and verdict in ("escalate", "investigate"):
        impact_match = impact >= 0.0
    else:
        impact_match = abs(impact - task.expected_impact_usd) <= tol

    completed = valid_schema and verdict_match and order_id_match and impact_match
    return {
        "task_completed": completed,
        "valid_schema": valid_schema,
        "verdict_match": verdict_match,
        "order_id_match": order_id_match,
        "impact_match": impact_match,
        "fault_recovered": completed if task.fault_injected else None,
    }
