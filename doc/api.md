# API & MCP Tool Specification

## 1. FastAPI Inspection Server (`src/agent_loop/api/app.py`)

Start locally with:

```bash
uv run uvicorn agent_loop.api.app:app --port 8000
```

### `GET /health`

Returns server readiness and artifact presence.

```json
{
  "status": "ok",
  "results_available": true,
  "traces_available": true,
  "hf_token_configured": false
}
```

### `GET /`

Serves the self-contained single-page trace & benchmark inspector (`ui/index.html`).

### `GET /api/results`

Returns the complete live benchmark summary and per-task comparison from `bench/results/results.json`.

### `GET /api/traces`

Lists recorded benchmark runs from `bench/results/live_traces.jsonl`.

Query parameters:
- `mode` (`scratch_mcp` | `baseline`, optional)
- `status` (`pass` | `fail`, optional)
- `fault_only` (`true` | `false`, default `false`)

### `GET /api/traces/{run_id}`

Returns the full evaluation record and step-by-step `TranscriptLedger` for a specific run (e.g. `scratch-F01`, `baseline-F01`, `scratch-F04`). Returns `404` if unknown.

### `GET /api/architecture.svg`

Serves the rendered Excalidraw architecture SVG (`doc/architecture.svg`).

### `POST /api/runs`

Executes a run through `ScratchAgentLoop` and a fresh SQLite-backed `MCPServer`.

Request body:

```json
{
  "task_id": "DEMO-01",
  "order_id": "ORD-1006",
  "prompt": "Investigate order ORD-1006, verify stock_availability, check POL-STOCK-01, and return FinalReport JSON.",
  "inject_transient_fault": true,
  "use_live_llm": false,
  "model": "Qwen/Qwen2.5-72B-Instruct"
}
```

- When `use_live_llm` is `false` (default), runs with `ScriptedLLMProvider` against the real MCP server and SQLite database so offline callers and CI can verify retry/validation traces with zero network access.
- When `use_live_llm` is `true`, uses `HFRouterClient` with `HF_TOKEN` from the server environment.

---

## 2. MCP Server Tools (`python -m agent_loop.mcp_server`)

Transport: official `mcp` Python SDK JSON-RPC 2.0 (`stdio` via `agent-loop-mcp` / `python -m agent_loop.mcp_server`, or in-memory `Client(server)`).

| Tool | Parameters | Returns (JSON string) |
|---|---|---|
| `search_records` | `entity: str`, `query: str`, `limit: int = 10` | `{"entity", "query", "count", "records": [...]}` |
| `get_record_detail` | `entity: str`, `record_id: str` | Full order + per-warehouse inventory + linked incidents, or `{"error": true, "error_code": "NOT_FOUND"}` |
| `check_policy` | `policy_code: str`, `value: float \| None = None` | Policy rule + `threshold_triggered` boolean when `value` is given |
| `calculate_metric` | `operation: str`, `values: list[float]` | Deterministic result for `sum`, `diff`, `product`, `total_value`, `ratio`, `margin`, `shortfall`, `avg` |
| `verify_constraint` | `order_id: str`, `constraint_type: str` | Pass/fail evaluation for `stock_availability`, `fraud_threshold`, `sla_breach`, `refund_eligibility`, `bulk_approval`, `margin_check` |
| `submit_structured_report` | `task_id`, `order_id`, `verdict`, `confidence`, `recommended_action`, `evidence_ids`, `total_impact_usd` | Persists validated row into SQLite `reports` table and returns `report_id` |

---

## 3. Structured Output Contract (`FinalReport` — Pydantic v2)

```json
{
  "order_id": "ORD-1006",
  "verdict": "reallocate",
  "root_cause": "WH-EAST has only 2 available units of SKU-GPU-4090 vs 8 required (shortfall of 6); WH-WEST has 30 available.",
  "recommended_action": "Reallocate 8 units of SKU-GPU-4090 from WH-WEST per POL-STOCK-01.",
  "total_impact_usd": 25600.0,
  "evidence_ids": ["ORD-1006", "POL-STOCK-01", "WH-WEST"],
  "confidence": 0.96
}
```

`ConfigDict(extra="forbid")` rejects any undeclared keys. `verdict` is restricted to `approve | reject | escalate | reallocate | investigate`. `confidence` must satisfy `0.0 <= confidence <= 1.0`.
