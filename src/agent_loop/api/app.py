"""FastAPI inspection server for live benchmark results, step-by-step traces, and on-demand runs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from agent_loop.core import (
    HFRouterClient,
    LLMResponse,
    LoopConfig,
    ScratchAgentLoop,
    ScriptedLLMProvider,
    ToolCallRequest,
    UsageMetrics,
)
from agent_loop.core.llm_client import DEFAULT_MODEL
from agent_loop.mcp_client import MCPToolBridge
from agent_loop.mcp_server import FaultInjector, FaultRule, create_ops_mcp_server

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_PATH = REPO_ROOT / "bench" / "results" / "results.json"
TRACES_PATH = REPO_ROOT / "bench" / "results" / "live_traces.jsonl"
ARCH_SVG_PATH = REPO_ROOT / "doc" / "architecture.svg"
UI_DIR = REPO_ROOT / "ui"
UI_INDEX_PATH = UI_DIR / "index.html"
UI_DATA_DIR = UI_DIR / "data"


class RunRequest(BaseModel):
    task_id: str = Field(default="DEMO-01", min_length=1)
    order_id: str = Field(default="ORD-1006", min_length=1)
    prompt: str = Field(
        default="Investigate order ORD-1006, verify stock_availability, check POL-STOCK-01, calculate shortfall, and output FinalReport JSON."
    )
    inject_transient_fault: bool = Field(default=False)
    use_live_llm: bool = Field(default=False)
    model: str = Field(default=DEFAULT_MODEL)


def _load_results() -> dict[str, Any]:
    if not RESULTS_PATH.exists():
        return {"summary": {}, "categories": {}, "tasks": []}
    return json.loads(RESULTS_PATH.read_text())


def _load_traces() -> list[dict[str, Any]]:
    if not TRACES_PATH.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in TRACES_PATH.read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def create_app() -> FastAPI:
    app = FastAPI(
        title="agent-loop-from-scratch",
        version="0.1.0",
        description="Inspect live benchmark runs, deterministic state-machine transcripts, retries, and MCP tool calls.",
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "results_available": RESULTS_PATH.exists(),
            "traces_available": TRACES_PATH.exists(),
            "hf_token_configured": bool(os.environ.get("HF_TOKEN")),
        }

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        if not UI_INDEX_PATH.exists():
            return HTMLResponse("<h1>agent-loop-from-scratch UI not built yet</h1>")
        return HTMLResponse(UI_INDEX_PATH.read_text())

    @app.get("/api/results")
    async def get_results() -> dict[str, Any]:
        return _load_results()

    @app.get("/api/traces")
    async def list_traces(
        mode: str | None = None,
        fault_only: bool = False,
        status: str | None = None,
    ) -> dict[str, Any]:
        records = _load_traces()
        items: list[dict[str, Any]] = []
        for rec in records:
            run = rec["run"]
            ev = rec["eval"]
            if mode and run["mode"] != mode:
                continue
            if fault_only and not rec.get("fault_injected"):
                continue
            if status == "pass" and not ev["task_completed"]:
                continue
            if status == "fail" and ev["task_completed"]:
                continue
            items.append(
                {
                    "run_id": run["run_id"],
                    "task_id": rec["task_id"],
                    "category": rec["category"],
                    "order_id": rec["order_id"],
                    "mode": run["mode"],
                    "fault_injected": rec.get("fault_injected", False),
                    "fault_kind": rec.get("fault_kind"),
                    "completed": ev["task_completed"],
                    "valid_schema": ev["valid_schema"],
                    "verdict": run["report"]["verdict"] if run.get("report") else None,
                    "expected_verdicts": rec.get("expected_verdicts", []),
                    "final_state": run["final_state"],
                    "steps_used": run["steps_used"],
                    "tool_calls": run["tool_calls"],
                    "tool_retries": run["tool_retries"],
                    "arg_repairs": run["arg_repairs"],
                    "schema_repairs": run["schema_repairs"],
                    "cycle_detections": run["cycle_detections"],
                    "total_latency_ms": run["total_latency_ms"],
                    "total_tokens": run["total_tokens"],
                    "cost_usd": run["cost_usd"],
                    "error": run.get("error"),
                }
            )
        return {"count": len(items), "traces": items}

    @app.get("/api/traces/{run_id}")
    async def get_trace(run_id: str) -> dict[str, Any]:
        for rec in _load_traces():
            if rec["run"]["run_id"] == run_id:
                return rec
        raise HTTPException(status_code=404, detail=f"Trace '{run_id}' not found.")

    @app.get("/api/architecture.svg")
    @app.get("/architecture.svg")
    async def get_architecture_svg() -> FileResponse:
        ui_svg = UI_DIR / "architecture.svg"
        svg_path = ui_svg if ui_svg.exists() else ARCH_SVG_PATH
        if not svg_path.exists():
            raise HTTPException(status_code=404, detail="architecture.svg not found.")
        return FileResponse(svg_path, media_type="image/svg+xml")

    @app.get("/data/{filename}")
    async def get_static_data(filename: str) -> FileResponse:
        if filename not in {"results.json", "traces.json"}:
            raise HTTPException(status_code=404, detail=f"Unknown data artifact '{filename}'.")
        data_path = UI_DATA_DIR / filename
        if not data_path.exists():
            raise HTTPException(status_code=404, detail=f"Static artifact '{filename}' not built yet.")
        return FileResponse(data_path, media_type="application/json")

    @app.post("/api/runs")
    async def execute_run(req: RunRequest) -> dict[str, Any]:
        rules = (
            [FaultRule(tool_name="get_record_detail", fault_type="transient_error", fail_first_n=2)]
            if req.inject_transient_fault
            else []
        )
        injector = FaultInjector(rules=rules)
        server, store, _ = create_ops_mcp_server(fault_injector=injector)
        client: HFRouterClient | None = None
        try:
            if req.use_live_llm:
                if not os.environ.get("HF_TOKEN"):
                    raise HTTPException(status_code=400, detail="HF_TOKEN is not set on the server.")
                client = HFRouterClient(model=req.model)
                provider: Any = client
            else:
                # Deterministic offline run exercising real MCP server + retry + Pydantic validation
                provider = ScriptedLLMProvider(
                    turns=[
                        LLMResponse(
                            content=None,
                            tool_calls=[
                                ToolCallRequest(
                                    "demo_1",
                                    "get_record_detail",
                                    json.dumps({"entity": "orders", "record_id": req.order_id}),
                                ),
                                ToolCallRequest(
                                    "demo_2",
                                    "verify_constraint",
                                    json.dumps({"order_id": req.order_id, "constraint_type": "stock_availability"}),
                                ),
                            ],
                            finish_reason="tool_calls",
                            usage=UsageMetrics(prompt_tokens=420, completion_tokens=48, total_tokens=468, cost_usd=0.0),
                            latency_ms=4.0,
                        ),
                        LLMResponse(
                            content=json.dumps(
                                {
                                    "order_id": req.order_id,
                                    "verdict": "reallocate" if req.order_id == "ORD-1006" else "investigate",
                                    "root_cause": f"Inspected {req.order_id} via real MCP server over SQLite.",
                                    "recommended_action": "Follow policy-verified warehouse fulfillment path.",
                                    "total_impact_usd": 25600.0 if req.order_id == "ORD-1006" else 0.0,
                                    "evidence_ids": [req.order_id, "POL-STOCK-01"],
                                    "confidence": 0.95,
                                }
                            ),
                            tool_calls=[],
                            finish_reason="stop",
                            usage=UsageMetrics(prompt_tokens=680, completion_tokens=72, total_tokens=752, cost_usd=0.0),
                            latency_ms=3.0,
                        ),
                    ],
                    model="scripted-offline-demo",
                )

            async with MCPToolBridge(server=server) as bridge:
                loop = ScratchAgentLoop(
                    provider=provider,
                    mcp_bridge=bridge,
                    config=LoopConfig(max_steps=8, max_tool_retries=2, tool_retry_base_delay_s=0.05),
                )
                result = await loop.run(req.task_id, req.prompt)
                return {"fault_events": injector.triggered_events, "run": result.to_dict()}
        finally:
            store.close()
            if client is not None:
                await client.aclose()

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run("agent_loop.api.app:app", host="0.0.0.0", port=8000, reload=False)
