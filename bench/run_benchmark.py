"""Run the 30-task live benchmark on Hugging Face Inference Router comparing Baseline vs Scratch MCP Loop."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Allow running directly via `uv run python bench/run_benchmark.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_loop.core import (  # noqa: E402
    BaselineAgentLoop,
    HFRouterClient,
    LLMProvider,
    LLMResponse,
    LoopConfig,
    ScratchAgentLoop,
    ToolCallRequest,
)
from agent_loop.core.llm_client import DEFAULT_MODEL  # noqa: E402
from agent_loop.mcp_client import MCPToolBridge  # noqa: E402
from agent_loop.mcp_server import FaultInjector, create_ops_mcp_server  # noqa: E402
from bench.tasks import TASKS, BenchmarkTask, evaluate_run  # noqa: E402


class SymmetricWireFaultProvider:
    """Wraps a real LLMProvider and injects one symmetric mid-stream JSON truncation on the first tool call.

    Applied identically to BOTH Baseline and Scratch on F03 so the comparison is 100% symmetric and live.
    """

    def __init__(self, inner: LLMProvider) -> None:
        self._inner = inner
        self.model = inner.model
        self._injected = False

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = "auto",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        resp = await self._inner.complete(
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if not self._injected and resp.tool_calls:
            self._injected = True
            first = resp.tool_calls[0]
            truncated = first.raw_arguments.rstrip()
            if truncated.endswith("}"):
                truncated = truncated[:-1]
            else:
                truncated = truncated + ',"broken'
            corrupted = ToolCallRequest(
                call_id=first.call_id,
                name=first.name,
                raw_arguments=truncated,
            )
            return LLMResponse(
                content=resp.content,
                tool_calls=[corrupted, *resp.tool_calls[1:]],
                finish_reason=resp.finish_reason,
                usage=resp.usage,
                latency_ms=resp.latency_ms,
                retries=resp.retries,
                raw_message=resp.raw_message,
            )
        return resp


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return round(ordered[f], 2)
    return round(ordered[f] + (ordered[c] - ordered[f]) * (k - f), 2)


def _summarize_mode(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    completed = sum(1 for r in records if r["eval"]["task_completed"])
    valid_schema = sum(1 for r in records if r["eval"]["valid_schema"])
    verdict_ok = sum(1 for r in records if r["eval"]["verdict_match"])

    fault_recs = [r for r in records if r["fault_injected"]]
    fault_ok = sum(1 for r in fault_recs if r["eval"]["task_completed"])
    normal_recs = [r for r in records if not r["fault_injected"]]
    normal_ok = sum(1 for r in normal_recs if r["eval"]["task_completed"])

    latencies = [float(r["run"]["total_latency_ms"]) for r in records]
    steps = [int(r["run"]["steps_used"]) for r in records]
    prompt_tokens = sum(int(r["run"]["prompt_tokens"]) for r in records)
    completion_tokens = sum(int(r["run"]["completion_tokens"]) for r in records)
    total_tokens = sum(int(r["run"]["total_tokens"]) for r in records)
    cost_usd = sum(float(r["run"]["cost_usd"]) for r in records)

    return {
        "tasks_total": n,
        "tasks_completed": completed,
        "task_completion_rate_pct": round(100.0 * completed / n, 1) if n else 0.0,
        "normal_tasks_completed": normal_ok,
        "normal_tasks_total": len(normal_recs),
        "normal_completion_rate_pct": round(100.0 * normal_ok / len(normal_recs), 1) if normal_recs else 0.0,
        "pydantic_valid_count": valid_schema,
        "pydantic_validity_pct": round(100.0 * valid_schema / n, 1) if n else 0.0,
        "verdict_accuracy_pct": round(100.0 * verdict_ok / n, 1) if n else 0.0,
        "fault_tasks_recovered": fault_ok,
        "fault_tasks_total": len(fault_recs),
        "fault_recovery_rate_pct": round(100.0 * fault_ok / len(fault_recs), 1) if fault_recs else 0.0,
        "avg_steps": round(statistics.mean(steps), 2) if steps else 0.0,
        "median_latency_ms": _percentile(latencies, 50),
        "p95_latency_ms": _percentile(latencies, 95),
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "total_cost_usd": round(cost_usd, 6),
        "total_tool_calls": sum(int(r["run"]["tool_calls"]) for r in records),
        "total_tool_retries": sum(int(r["run"]["tool_retries"]) for r in records),
        "total_llm_retries": sum(int(r["run"]["llm_retries"]) for r in records),
        "total_schema_repairs": sum(int(r["run"]["schema_repairs"]) for r in records),
        "total_arg_repairs": sum(int(r["run"]["arg_repairs"]) for r in records),
        "total_cycle_detections": sum(int(r["run"]["cycle_detections"]) for r in records),
    }


async def _run_one(
    task: BenchmarkTask,
    mode: str,
    base_client: HFRouterClient,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    async with sem:
        injector = FaultInjector(rules=list(task.fault_rules))
        server, store, _ = create_ops_mcp_server(fault_injector=injector)
        provider: LLMProvider = (
            SymmetricWireFaultProvider(base_client) if task.corrupt_first_tool_arg_json else base_client
        )

        try:
            async with MCPToolBridge(server=server) as bridge:
                if mode == "scratch_mcp":
                    loop = ScratchAgentLoop(
                        provider=provider,
                        mcp_bridge=bridge,
                        config=LoopConfig(
                            max_steps=10,
                            max_tool_retries=2,
                            tool_retry_base_delay_s=0.15,
                            max_schema_repairs=2,
                            cycle_warn_after=1,
                            cycle_halt_after=2,
                        ),
                    )
                    res = await loop.run(task.task_id, task.prompt, run_id=f"scratch-{task.task_id}")
                else:
                    baseline = BaselineAgentLoop(
                        provider=provider,
                        mcp_bridge=bridge,
                        hard_safety_cap=6,
                    )
                    res = await baseline.run(task.task_id, task.prompt, run_id=f"baseline-{task.task_id}")
        finally:
            store.close()

        run_dict = res.to_dict()
        ev = evaluate_run(task, run_dict)
        record = {
            "task_id": task.task_id,
            "category": task.category,
            "order_id": task.order_id,
            "fault_injected": task.fault_injected,
            "fault_kind": task.fault_kind,
            "expected_verdicts": list(task.expected_verdicts),
            "expected_impact_usd": task.expected_impact_usd,
            "fault_events": injector.triggered_events,
            "eval": ev,
            "run": run_dict,
        }
        status_icon = "PASS" if ev["task_completed"] else "FAIL"
        verdict_got = run_dict["report"]["verdict"] if run_dict["report"] else run_dict["final_state"]
        print(
            f"[{mode:11s}] {task.task_id} ({task.category:22s}) -> {status_icon} "
            f"| verdict={verdict_got:10s} | steps={run_dict['steps_used']} "
            f"| retries={run_dict['tool_retries']} | arg_rep={run_dict['arg_repairs']} "
            f"| sch_rep={run_dict['schema_repairs']} | cyc={run_dict['cycle_detections']} "
            f"| {run_dict['total_latency_ms']:.0f}ms | ${run_dict['cost_usd']:.6f}",
            flush=True,
        )
        return record


async def main_async(args: argparse.Namespace) -> None:
    selected_tasks = TASKS
    if args.only:
        ids = {x.strip().upper() for x in args.only.split(",") if x.strip()}
        selected_tasks = [t for t in TASKS if t.task_id.upper() in ids]

    client = HFRouterClient(model=args.model, max_retries=3, base_delay_s=0.6)
    sem = asyncio.Semaphore(args.concurrency)
    try:
        coros = []
        for task in selected_tasks:
            coros.append(_run_one(task, "baseline", client, sem))
            coros.append(_run_one(task, "scratch_mcp", client, sem))
        all_records = await asyncio.gather(*coros)
    finally:
        await client.aclose()

    # Deterministic ordering: by task order, baseline then scratch_mcp
    task_order = {t.task_id: idx for idx, t in enumerate(selected_tasks)}
    all_records.sort(key=lambda r: (task_order[r["task_id"]], 0 if r["run"]["mode"] == "baseline" else 1))

    base_records = [r for r in all_records if r["run"]["mode"] == "baseline"]
    scratch_records = [r for r in all_records if r["run"]["mode"] == "scratch_mcp"]

    base_summary = _summarize_mode(base_records)
    scratch_summary = _summarize_mode(scratch_records)

    # Category breakdown
    categories: dict[str, dict[str, Any]] = {}
    for cat in sorted({t.category for t in selected_tasks}):
        b_cat = [r for r in base_records if r["category"] == cat]
        s_cat = [r for r in scratch_records if r["category"] == cat]
        categories[cat] = {
            "tasks": len(s_cat),
            "baseline_completed": sum(1 for r in b_cat if r["eval"]["task_completed"]),
            "scratch_completed": sum(1 for r in s_cat if r["eval"]["task_completed"]),
            "baseline_valid_schema": sum(1 for r in b_cat if r["eval"]["valid_schema"]),
            "scratch_valid_schema": sum(1 for r in s_cat if r["eval"]["valid_schema"]),
        }

    # Per-task compact comparison for UI & README inspection
    per_task: list[dict[str, Any]] = []
    b_by_id = {r["task_id"]: r for r in base_records}
    s_by_id = {r["task_id"]: r for r in scratch_records}
    for task in selected_tasks:
        br = b_by_id[task.task_id]
        sr = s_by_id[task.task_id]
        per_task.append(
            {
                "task_id": task.task_id,
                "category": task.category,
                "order_id": task.order_id,
                "fault_injected": task.fault_injected,
                "fault_kind": task.fault_kind,
                "expected_verdicts": list(task.expected_verdicts),
                "expected_impact_usd": task.expected_impact_usd,
                "baseline": {
                    "run_id": br["run"]["run_id"],
                    "completed": br["eval"]["task_completed"],
                    "valid_schema": br["eval"]["valid_schema"],
                    "verdict": br["run"]["report"]["verdict"] if br["run"]["report"] else None,
                    "final_state": br["run"]["final_state"],
                    "steps": br["run"]["steps_used"],
                    "latency_ms": br["run"]["total_latency_ms"],
                    "tokens": br["run"]["total_tokens"],
                    "cost_usd": br["run"]["cost_usd"],
                    "error": br["run"]["error"],
                },
                "scratch_mcp": {
                    "run_id": sr["run"]["run_id"],
                    "completed": sr["eval"]["task_completed"],
                    "valid_schema": sr["eval"]["valid_schema"],
                    "verdict": sr["run"]["report"]["verdict"] if sr["run"]["report"] else None,
                    "final_state": sr["run"]["final_state"],
                    "steps": sr["run"]["steps_used"],
                    "latency_ms": sr["run"]["total_latency_ms"],
                    "tokens": sr["run"]["total_tokens"],
                    "cost_usd": sr["run"]["cost_usd"],
                    "tool_retries": sr["run"]["tool_retries"],
                    "arg_repairs": sr["run"]["arg_repairs"],
                    "schema_repairs": sr["run"]["schema_repairs"],
                    "cycle_detections": sr["run"]["cycle_detections"],
                    "error": sr["run"]["error"],
                },
            }
        )

    results = {
        "benchmark": "ops-investigation-30-task-live",
        "generated_at": datetime.now(UTC).isoformat(),
        "provider": "https://router.huggingface.co/v1/chat/completions",
        "model": args.model,
        "mcp_transport": "official mcp Python SDK (MCPServer + Client JSON-RPC 2.0)",
        "summary": {
            "baseline": base_summary,
            "scratch_mcp": scratch_summary,
        },
        "categories": categories,
        "tasks": per_task,
    }

    out_dir = ROOT / "bench" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    traces_path = out_dir / "live_traces.jsonl"

    results_path.write_text(json.dumps(results, indent=2) + "\n")
    with traces_path.open("w") as f:
        for rec in all_records:
            f.write(json.dumps(rec) + "\n")

    print("\n=== LIVE BENCHMARK SUMMARY ===", flush=True)
    print(json.dumps(results["summary"], indent=2), flush=True)
    print(f"Saved: {results_path} and {traces_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live 30-task HF Router benchmark.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF Router model ID")
    parser.add_argument("--concurrency", type=int, default=4, help="Max concurrent live runs")
    parser.add_argument("--only", default="", help="Comma-separated subset of task IDs (e.g. T01,F01)")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
