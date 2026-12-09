"""Deterministic SQLite operations store for order, inventory, policy, and incident investigations."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    customer_tier TEXT NOT NULL,
    sku TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    status TEXT NOT NULL,
    warehouse_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    ship_by TEXT NOT NULL,
    days_overdue INTEGER NOT NULL,
    fraud_score REAL NOT NULL,
    return_requested INTEGER NOT NULL DEFAULT 0,
    days_since_delivery INTEGER,
    notes TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS inventory (
    sku TEXT NOT NULL,
    warehouse_id TEXT NOT NULL,
    product_name TEXT NOT NULL,
    on_hand INTEGER NOT NULL,
    reserved INTEGER NOT NULL,
    reorder_point INTEGER NOT NULL,
    unit_cost REAL NOT NULL,
    lead_time_days INTEGER NOT NULL,
    PRIMARY KEY (sku, warehouse_id)
);

CREATE TABLE IF NOT EXISTS policies (
    policy_code TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    threshold_value REAL,
    comparison TEXT NOT NULL,
    rule_text TEXT NOT NULL,
    escalation_required INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS incidents (
    incident_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    root_cause TEXT NOT NULL,
    status TEXT NOT NULL,
    opened_at TEXT NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);

CREATE TABLE IF NOT EXISTS reports (
    report_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    verdict TEXT NOT NULL,
    confidence REAL NOT NULL,
    recommended_action TEXT NOT NULL,
    evidence_ids_json TEXT NOT NULL,
    total_impact_usd REAL NOT NULL,
    submitted_at TEXT NOT NULL
);
"""

# Seeded deterministic dataset covering 25 orders, 10 SKUs across 3 warehouses, 8 policies, 8 incidents.
SEED_INVENTORY: list[tuple[Any, ...]] = [
    ("SKU-GPU-4090", "WH-EAST", "H100 PCIe Compute Card", 12, 10, 8, 2200.0, 14),
    ("SKU-GPU-4090", "WH-WEST", "H100 PCIe Compute Card", 35, 5, 8, 2200.0, 14),
    ("SKU-GPU-4090", "WH-CENTRAL", "H100 PCIe Compute Card", 4, 4, 6, 2200.0, 14),
    ("SKU-NVME-8T", "WH-EAST", "Enterprise NVMe 8TB Gen5", 90, 20, 25, 420.0, 5),
    ("SKU-NVME-8T", "WH-WEST", "Enterprise NVMe 8TB Gen5", 14, 12, 20, 420.0, 5),
    ("SKU-NVME-8T", "WH-CENTRAL", "Enterprise NVMe 8TB Gen5", 60, 10, 20, 420.0, 5),
    ("SKU-NIC-400G", "WH-EAST", "400GbE InfiniBand NIC", 6, 5, 10, 680.0, 9),
    ("SKU-NIC-400G", "WH-WEST", "400GbE InfiniBand NIC", 42, 8, 10, 680.0, 9),
    ("SKU-NIC-400G", "WH-CENTRAL", "400GbE InfiniBand NIC", 18, 6, 10, 680.0, 9),
    ("SKU-PSU-3000", "WH-EAST", "3000W Redundant Titanium PSU", 110, 15, 20, 190.0, 4),
    ("SKU-PSU-3000", "WH-WEST", "3000W Redundant Titanium PSU", 80, 10, 20, 190.0, 4),
    ("SKU-RACK-42U", "WH-EAST", "42U Liquid-Cooled Rack Chassis", 3, 2, 4, 1500.0, 21),
    ("SKU-RACK-42U", "WH-WEST", "42U Liquid-Cooled Rack Chassis", 2, 2, 4, 1500.0, 21),
    ("SKU-RACK-42U", "WH-CENTRAL", "42U Liquid-Cooled Rack Chassis", 11, 1, 4, 1500.0, 21),
    ("SKU-RAM-256", "WH-EAST", "256GB DDR5 ECC RDIMM", 200, 40, 50, 310.0, 6),
    ("SKU-RAM-256", "WH-WEST", "256GB DDR5 ECC RDIMM", 25, 22, 30, 310.0, 6),
    ("SKU-OPTIC-QSFP", "WH-EAST", "QSFP-DD 400G Transceiver", 500, 100, 80, 110.0, 3),
    ("SKU-OPTIC-QSFP", "WH-WEST", "QSFP-DD 400G Transceiver", 30, 28, 40, 110.0, 3),
    ("SKU-SWITCH-64P", "WH-EAST", "64-Port 400G Leaf Switch", 5, 4, 5, 4100.0, 18),
    ("SKU-SWITCH-64P", "WH-CENTRAL", "64-Port 400G Leaf Switch", 14, 2, 5, 4100.0, 18),
    ("SKU-CABLE-DAC", "WH-EAST", "3m Active Copper DAC Cable", 400, 50, 60, 45.0, 2),
    ("SKU-CHASSIS-2U", "WH-WEST", "2U Dual-Socket Server Chassis", 16, 14, 10, 850.0, 10),
    ("SKU-CHASSIS-2U", "WH-CENTRAL", "2U Dual-Socket Server Chassis", 28, 4, 10, 850.0, 10),
]

SEED_POLICIES: list[tuple[Any, ...]] = [
    ("POL-FRAUD-01", "fraud", 0.80, "gte", "Orders with fraud_score >= 0.80 must be rejected immediately.", 1),
    ("POL-FRAUD-02", "fraud", 0.55, "gte", "Orders with 0.55 <= fraud_score < 0.80 require manual compliance escalation.", 1),
    ("POL-BULK-01", "approval", 25000.0, "gt", "Orders with total order value > $25,000 require finance escalation unless customer_tier is enterprise and fraud_score < 0.25.", 1),
    ("POL-STOCK-01", "inventory", 0.0, "lt", "If available stock (on_hand - reserved) in assigned warehouse < order quantity, reallocate from another warehouse with sufficient available stock; if none has enough, escalate.", 0),
    ("POL-SLA-01", "sla", 2.0, "gt", "Orders overdue by > 2 days trigger an SLA breach requiring escalation and expedited shipment review.", 1),
    ("POL-REFUND-01", "refund", 30.0, "lte", "Return requests within 30 days of delivery are eligible for refund approval; beyond 30 days must be rejected unless an open P1 incident exists.", 0),
    ("POL-MISSING-01", "data_integrity", None, "none", "If a referenced order or SKU cannot be found in the database, never guess values; immediately escalate with verdict='escalate'.", 1),
    ("POL-MARGIN-01", "finance", 0.15, "lt", "Orders with gross margin ratio below 0.15 require pricing review escalation.", 1),
]

SEED_ORDERS: list[tuple[Any, ...]] = [
    # Fraud & compliance cases
    ("ORD-1001", "CUST-ACME", "standard", "SKU-GPU-4090", 2, 3200.0, "pending_review", "WH-WEST", "2026-11-20", "2026-11-24", 0, 0.91, 0, None, "Velocity alert: 4 mismatched billing cards in 10 minutes."),
    ("ORD-1002", "CUST-NOVA", "enterprise", "SKU-NVME-8T", 20, 620.0, "pending_review", "WH-EAST", "2026-11-21", "2026-11-26", 0, 0.12, 0, None, "Standard quarterly storage refresh."),
    ("ORD-1003", "CUST-ORBIT", "standard", "SKU-NIC-400G", 5, 950.0, "pending_review", "WH-WEST", "2026-11-21", "2026-11-25", 0, 0.68, 0, None, "New shipping address in different country from billing IP."),
    ("ORD-1004", "CUST-VORTEX", "standard", "SKU-GPU-4090", 10, 3100.0, "pending_review", "WH-WEST", "2026-11-22", "2026-11-28", 0, 0.18, 0, None, "Large non-enterprise GPU purchase exceeding $25k bulk cap."),
    ("ORD-1005", "CUST-APEX", "enterprise", "SKU-GPU-4090", 10, 3100.0, "pending_review", "WH-WEST", "2026-11-22", "2026-11-28", 0, 0.11, 0, None, "Pre-approved enterprise cluster expansion."),
    # Inventory shortfall & reallocation cases
    ("ORD-1006", "CUST-HELIX", "enterprise", "SKU-GPU-4090", 8, 3200.0, "backordered", "WH-EAST", "2026-11-19", "2026-11-25", 0, 0.08, 0, None, "WH-EAST only has 2 available; check WH-WEST."),
    ("ORD-1007", "CUST-PULSE", "standard", "SKU-NIC-400G", 10, 920.0, "backordered", "WH-EAST", "2026-11-20", "2026-11-25", 0, 0.14, 0, None, "WH-EAST short on NICs; check alternate hubs."),
    ("ORD-1008", "CUST-STRATA", "enterprise", "SKU-RACK-42U", 6, 2100.0, "backordered", "WH-EAST", "2026-11-18", "2026-11-24", 0, 0.09, 0, None, "WH-EAST has 1 available; WH-CENTRAL has 10 available."),
    ("ORD-1009", "CUST-KINETIC", "standard", "SKU-RACK-42U", 15, 2100.0, "backordered", "WH-EAST", "2026-11-18", "2026-11-24", 0, 0.10, 0, None, "Exceeds available stock at every single warehouse."),
    ("ORD-1010", "CUST-QUARTZ", "standard", "SKU-OPTIC-QSFP", 25, 165.0, "backordered", "WH-WEST", "2026-11-20", "2026-11-26", 0, 0.05, 0, None, "WH-WEST has 2 available; WH-EAST has 400 available."),
    # SLA breach & incident cases
    ("ORD-1011", "CUST-SOLAR", "enterprise", "SKU-SWITCH-64P", 3, 5400.0, "delayed", "WH-EAST", "2026-11-10", "2026-11-15", 5, 0.04, 0, None, "Delayed 5 days past ship_by due to customs hold."),
    ("ORD-1012", "CUST-ZENITH", "standard", "SKU-RAM-256", 16, 440.0, "delayed", "WH-EAST", "2026-11-18", "2026-11-22", 1, 0.06, 0, None, "1 day overdue; within 2-day SLA threshold, plenty of stock."),
    ("ORD-1013", "CUST-COBALT", "enterprise", "SKU-CHASSIS-2U", 4, 1250.0, "delayed", "WH-WEST", "2026-11-12", "2026-11-16", 4, 0.07, 0, None, "4 days overdue + open P1 carrier outage incident."),
    ("ORD-1014", "CUST-EMBER", "standard", "SKU-PSU-3000", 12, 280.0, "delayed", "WH-EAST", "2026-11-11", "2026-11-15", 6, 0.15, 0, None, "6 days overdue; dock conveyor fault."),
    ("ORD-1015", "CUST-PRISM", "enterprise", "SKU-CABLE-DAC", 40, 72.0, "shipped", "WH-EAST", "2026-11-19", "2026-11-22", 0, 0.03, 0, 2, "Shipped on time; minor P3 tracking lag incident resolved."),
    # Refund eligibility cases
    ("ORD-1016", "CUST-DELTA", "standard", "SKU-NVME-8T", 4, 620.0, "delivered", "WH-EAST", "2026-11-01", "2026-11-05", 0, 0.05, 1, 12, "Customer requested return within 12 days of delivery."),
    ("ORD-1017", "CUST-SIGMA", "standard", "SKU-PSU-3000", 6, 280.0, "delivered", "WH-WEST", "2026-09-25", "2026-09-29", 0, 0.09, 1, 48, "Return requested 48 days after delivery; no incident on file."),
    ("ORD-1018", "CUST-OMEGA", "enterprise", "SKU-SWITCH-64P", 2, 5400.0, "delivered", "WH-CENTRAL", "2026-09-30", "2026-10-04", 0, 0.02, 1, 41, "Return requested at 41 days, but open P1 hardware defect incident exists."),
    ("ORD-1019", "CUST-LYNX", "standard", "SKU-RAM-256", 8, 440.0, "delivered", "WH-EAST", "2026-10-25", "2026-10-29", 0, 0.07, 1, 29, "Return requested on day 29 (within 30-day window)."),
    ("ORD-1020", "CUST-BOREAL", "standard", "SKU-CABLE-DAC", 20, 72.0, "delivered", "WH-EAST", "2026-09-10", "2026-09-14", 0, 0.11, 1, 65, "Return requested 65 days post-delivery; only closed P3 inquiry."),
    # Multi-constraint / margin / compound cases
    ("ORD-1021", "CUST-TITAN", "enterprise", "SKU-NVME-8T", 10, 450.0, "pending_review", "WH-EAST", "2026-11-22", "2026-11-27", 0, 0.05, 0, None, "Discounted unit price $450 vs unit cost $420 (6.67% margin < 15%)."),
    ("ORD-1022", "CUST-ATLAS", "enterprise", "SKU-RAM-256", 20, 440.0, "pending_review", "WH-WEST", "2026-11-22", "2026-11-27", 0, 0.06, 0, None, "WH-WEST has only 3 available; WH-EAST has 160 available."),
    ("ORD-1023", "CUST-DRIFT", "standard", "SKU-CHASSIS-2U", 5, 1250.0, "pending_review", "WH-WEST", "2026-11-21", "2026-11-26", 0, 0.85, 0, None, "Both stock shortfall AND high fraud score 0.85; fraud rejection takes precedence."),
    ("ORD-1024", "CUST-FORGE", "enterprise", "SKU-SWITCH-64P", 4, 5400.0, "pending_review", "WH-EAST", "2026-11-21", "2026-11-26", 0, 0.07, 0, None, "WH-EAST has 1 available; WH-CENTRAL has 12 available; healthy margin."),
    ("ORD-1025", "CUST-ARC", "standard", "SKU-PSU-3000", 15, 290.0, "pending_review", "WH-EAST", "2026-11-22", "2026-11-27", 0, 0.09, 0, None, "Clean order: sufficient stock, low fraud, healthy margin, under $25k."),
]

SEED_INCIDENTS: list[tuple[Any, ...]] = [
    ("INC-501", "ORD-1011", "P2", "Customs brokerage documentation mismatch at port", "open", "2026-11-16"),
    ("INC-502", "ORD-1013", "P1", "Regional freight carrier hub outage", "open", "2026-11-17"),
    ("INC-503", "ORD-1014", "P2", "Warehouse East conveyor PLC failure", "open", "2026-11-16"),
    ("INC-504", "ORD-1015", "P3", "Delayed carrier EDI tracking scan", "resolved", "2026-11-21"),
    ("INC-505", "ORD-1018", "P1", "Switch ASIC thermal runaway batch defect", "open", "2026-11-10"),
    ("INC-506", "ORD-1020", "P3", "Customer asked for packing slip copy", "closed", "2026-10-01"),
    ("INC-507", "ORD-1001", "P1", "Automated card-testing fraud cluster detected", "open", "2026-11-20"),
    ("INC-508", "ORD-1009", "P2", "Global supplier chassis allocation cap", "open", "2026-11-19"),
]


@dataclass
class OpsStore:
    """Thin SQLite repository for the operations investigation domain."""

    db_path: str = ":memory:"

    def __post_init__(self) -> None:
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.init_and_seed()

    def init_and_seed(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(SCHEMA_SQL)
        cur.executemany(
            "INSERT OR IGNORE INTO inventory VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            SEED_INVENTORY,
        )
        cur.executemany(
            "INSERT OR IGNORE INTO policies VALUES (?, ?, ?, ?, ?, ?)",
            SEED_POLICIES,
        )
        cur.executemany(
            "INSERT OR IGNORE INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            SEED_ORDERS,
        )
        cur.executemany(
            "INSERT OR IGNORE INTO incidents VALUES (?, ?, ?, ?, ?, ?)",
            SEED_INCIDENTS,
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def search_records(self, entity: str, query: str, limit: int = 10) -> list[dict[str, Any]]:
        entity_norm = entity.strip().lower()
        limit = max(1, min(int(limit), 25))
        like = f"%{query.strip()}%"
        cur = self.conn.cursor()
        if entity_norm in ("order", "orders"):
            rows = cur.execute(
                """
                SELECT order_id, customer_id, customer_tier, sku, quantity, unit_price,
                       status, warehouse_id, days_overdue, fraud_score, return_requested
                FROM orders
                WHERE order_id LIKE ? OR customer_id LIKE ? OR sku LIKE ? OR status LIKE ? OR warehouse_id LIKE ? OR notes LIKE ?
                ORDER BY order_id
                LIMIT ?
                """,
                (like, like, like, like, like, like, limit),
            ).fetchall()
        elif entity_norm in ("inventory", "stock", "sku"):
            rows = cur.execute(
                """
                SELECT sku, warehouse_id, product_name, on_hand, reserved,
                       (on_hand - reserved) AS available, reorder_point, unit_cost, lead_time_days
                FROM inventory
                WHERE sku LIKE ? OR warehouse_id LIKE ? OR product_name LIKE ?
                ORDER BY sku, warehouse_id
                LIMIT ?
                """,
                (like, like, like, limit),
            ).fetchall()
        elif entity_norm in ("incident", "incidents"):
            rows = cur.execute(
                """
                SELECT incident_id, order_id, severity, root_cause, status, opened_at
                FROM incidents
                WHERE incident_id LIKE ? OR order_id LIKE ? OR severity LIKE ? OR root_cause LIKE ? OR status LIKE ?
                ORDER BY incident_id
                LIMIT ?
                """,
                (like, like, like, like, like, limit),
            ).fetchall()
        elif entity_norm in ("policy", "policies"):
            rows = cur.execute(
                """
                SELECT policy_code, category, threshold_value, comparison, rule_text, escalation_required
                FROM policies
                WHERE policy_code LIKE ? OR category LIKE ? OR rule_text LIKE ?
                ORDER BY policy_code
                LIMIT ?
                """,
                (like, like, like, limit),
            ).fetchall()
        else:
            raise ValueError(f"Unsupported entity '{entity}'. Use one of: orders, inventory, incidents, policies.")
        return [dict(r) for r in rows]

    def get_record_detail(self, entity: str, record_id: str) -> dict[str, Any] | None:
        entity_norm = entity.strip().lower()
        cur = self.conn.cursor()
        if entity_norm in ("order", "orders"):
            row = cur.execute("SELECT * FROM orders WHERE order_id = ?", (record_id,)).fetchone()
            if not row:
                return None
            order = dict(row)
            order["total_value_usd"] = round(order["quantity"] * order["unit_price"], 2)
            inv_rows = cur.execute(
                """
                SELECT sku, warehouse_id, on_hand, reserved, (on_hand - reserved) AS available, unit_cost, lead_time_days
                FROM inventory WHERE sku = ? ORDER BY warehouse_id
                """,
                (order["sku"],),
            ).fetchall()
            inc_rows = cur.execute(
                "SELECT * FROM incidents WHERE order_id = ? ORDER BY incident_id",
                (record_id,),
            ).fetchall()
            order["sku_inventory_by_warehouse"] = [dict(r) for r in inv_rows]
            order["linked_incidents"] = [dict(r) for r in inc_rows]
            return order
        if entity_norm in ("inventory", "stock", "sku"):
            rows = cur.execute(
                """
                SELECT sku, warehouse_id, product_name, on_hand, reserved,
                       (on_hand - reserved) AS available, reorder_point, unit_cost, lead_time_days
                FROM inventory WHERE sku = ? ORDER BY warehouse_id
                """,
                (record_id,),
            ).fetchall()
            if not rows:
                return None
            return {"sku": record_id, "warehouses": [dict(r) for r in rows]}
        if entity_norm in ("incident", "incidents"):
            row = cur.execute("SELECT * FROM incidents WHERE incident_id = ?", (record_id,)).fetchone()
            return dict(row) if row else None
        if entity_norm in ("policy", "policies"):
            row = cur.execute("SELECT * FROM policies WHERE policy_code = ?", (record_id,)).fetchone()
            return dict(row) if row else None
        raise ValueError(f"Unsupported entity '{entity}'. Use one of: orders, inventory, incidents, policies.")

    def check_policy(self, policy_code: str, value: float | None = None) -> dict[str, Any] | None:
        cur = self.conn.cursor()
        row = cur.execute("SELECT * FROM policies WHERE policy_code = ?", (policy_code,)).fetchone()
        if not row:
            return None
        pol = dict(row)
        triggered: bool | None = None
        if value is not None and pol["threshold_value"] is not None:
            t = float(pol["threshold_value"])
            cmp_op = pol["comparison"]
            if cmp_op == "gte":
                triggered = value >= t
            elif cmp_op == "gt":
                triggered = value > t
            elif cmp_op == "lte":
                triggered = value <= t
            elif cmp_op == "lt":
                triggered = value < t
        pol["evaluated_value"] = value
        pol["threshold_triggered"] = triggered
        return pol

    def verify_constraint(self, order_id: str, constraint_type: str) -> dict[str, Any]:
        order = self.get_record_detail("orders", order_id)
        if not order:
            return {
                "order_id": order_id,
                "constraint_type": constraint_type,
                "status": "NOT_FOUND",
                "passed": False,
                "details": f"Order {order_id} does not exist. Follow POL-MISSING-01 and escalate.",
            }
        ctype = constraint_type.strip().lower()
        warehouses = order["sku_inventory_by_warehouse"]
        assigned = next((w for w in warehouses if w["warehouse_id"] == order["warehouse_id"]), None)
        assigned_avail = assigned["available"] if assigned else 0

        if ctype == "stock_availability":
            alternates = [
                {"warehouse_id": w["warehouse_id"], "available": w["available"]}
                for w in warehouses
                if w["warehouse_id"] != order["warehouse_id"] and w["available"] >= order["quantity"]
            ]
            passed = assigned_avail >= order["quantity"]
            return {
                "order_id": order_id,
                "constraint_type": ctype,
                "passed": passed,
                "assigned_warehouse": order["warehouse_id"],
                "assigned_available": assigned_avail,
                "required_quantity": order["quantity"],
                "shortfall": max(0, order["quantity"] - assigned_avail),
                "reallocation_candidates": alternates,
            }
        if ctype == "fraud_threshold":
            score = float(order["fraud_score"])
            action = "approve"
            if score >= 0.80:
                action = "reject"
            elif score >= 0.55:
                action = "escalate"
            return {
                "order_id": order_id,
                "constraint_type": ctype,
                "passed": score < 0.55,
                "fraud_score": score,
                "policy_action": action,
                "policy_code": "POL-FRAUD-01" if score >= 0.80 else ("POL-FRAUD-02" if score >= 0.55 else "NONE"),
            }
        if ctype == "sla_breach":
            overdue = int(order["days_overdue"])
            breached = overdue > 2
            return {
                "order_id": order_id,
                "constraint_type": ctype,
                "passed": not breached,
                "days_overdue": overdue,
                "sla_threshold_days": 2,
                "open_incidents": [i["incident_id"] for i in order["linked_incidents"] if i["status"] == "open"],
            }
        if ctype == "refund_eligibility":
            if not order["return_requested"]:
                return {
                    "order_id": order_id,
                    "constraint_type": ctype,
                    "passed": False,
                    "details": "No return has been requested on this order.",
                }
            days = order["days_since_delivery"]
            open_p1 = [i["incident_id"] for i in order["linked_incidents"] if i["severity"] == "P1" and i["status"] == "open"]
            eligible = (days is not None and days <= 30) or bool(open_p1)
            return {
                "order_id": order_id,
                "constraint_type": ctype,
                "passed": eligible,
                "days_since_delivery": days,
                "window_days": 30,
                "open_p1_incidents": open_p1,
                "policy_action": "approve" if eligible else "reject",
            }
        if ctype == "bulk_approval":
            total_val = float(order["total_value_usd"])
            exempt = order["customer_tier"] == "enterprise" and float(order["fraud_score"]) < 0.25
            needs_escalation = total_val > 25000.0 and not exempt
            return {
                "order_id": order_id,
                "constraint_type": ctype,
                "passed": not needs_escalation,
                "total_value_usd": total_val,
                "customer_tier": order["customer_tier"],
                "fraud_score": order["fraud_score"],
                "enterprise_exempt": exempt,
                "policy_action": "escalate" if needs_escalation else "approve",
            }
        if ctype == "margin_check":
            unit_cost = assigned["unit_cost"] if assigned else (warehouses[0]["unit_cost"] if warehouses else 0.0)
            margin_ratio = round((order["unit_price"] - unit_cost) / order["unit_price"], 4) if order["unit_price"] > 0 else 0.0
            passed = margin_ratio >= 0.15
            return {
                "order_id": order_id,
                "constraint_type": ctype,
                "passed": passed,
                "unit_price": order["unit_price"],
                "unit_cost": unit_cost,
                "margin_ratio": margin_ratio,
                "threshold": 0.15,
                "policy_action": "approve" if passed else "escalate",
            }
        raise ValueError(
            f"Unsupported constraint_type '{constraint_type}'. "
            "Use one of: stock_availability, fraud_threshold, sla_breach, refund_eligibility, bulk_approval, margin_check."
        )

    def submit_structured_report(
        self,
        task_id: str,
        order_id: str,
        verdict: str,
        confidence: float,
        recommended_action: str,
        evidence_ids: list[str],
        total_impact_usd: float,
    ) -> dict[str, Any]:
        allowed_verdicts = {"approve", "reject", "escalate", "reallocate", "investigate"}
        if verdict not in allowed_verdicts:
            raise ValueError(f"Invalid verdict '{verdict}'. Must be one of {sorted(allowed_verdicts)}.")
        if not (0.0 <= float(confidence) <= 1.0):
            raise ValueError(f"confidence must be between 0.0 and 1.0, got {confidence}.")
        report_id = f"RPT-{task_id}-{order_id}"
        submitted_at = datetime.now(UTC).isoformat()
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO reports
            (report_id, task_id, order_id, verdict, confidence, recommended_action, evidence_ids_json, total_impact_usd, submitted_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report_id,
                task_id,
                order_id,
                verdict,
                round(float(confidence), 4),
                recommended_action,
                json.dumps(evidence_ids),
                round(float(total_impact_usd), 2),
                submitted_at,
            ),
        )
        self.conn.commit()
        return {
            "report_id": report_id,
            "task_id": task_id,
            "order_id": order_id,
            "verdict": verdict,
            "total_impact_usd": round(float(total_impact_usd), 2),
            "persisted": True,
            "submitted_at": submitted_at,
        }

    def list_reports(self) -> list[dict[str, Any]]:
        cur = self.conn.cursor()
        rows = cur.execute("SELECT * FROM reports ORDER BY submitted_at DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["evidence_ids"] = json.loads(d.pop("evidence_ids_json"))
            out.append(d)
        return out
