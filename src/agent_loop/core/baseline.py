"""Unguarded naive baseline loop for side-by-side benchmark comparison.

Intentionally omits:
  - bounded exponential-backoff retry on transient MCP tool errors
  - tool argument JSON validation / type coercion repair
  - loop-cycle detection (repeats identical calls until hitting an unguarded step cutoff)
  - Pydantic v2 structured-output repair loop (validates final output once strictly)
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from agent_loop.core.llm_client import LLMProvider, LLMProviderError
from agent_loop.core.state import (
    AgentRunResult,
    FinalReport,
    LoopState,
    TranscriptLedger,
)
from agent_loop.mcp_client.bridge import MCPToolBridge

BASELINE_SYSTEM_PROMPT = """You are an operations investigation assistant. Use the available tools to investigate the order and output a JSON object with keys: order_id, verdict (approve | reject | escalate | reallocate | investigate), root_cause, recommended_action, total_impact_usd (full order value quantity * unit_price, or 0.0 if order not found), evidence_ids (non-empty list of IDs), and confidence (0.0 to 1.0)."""


class BaselineAgentLoop:
    """Naive unguarded loop: no tool retry, no arg guard, no cycle detector, no Pydantic repair."""

    def __init__(
        self,
        provider: LLMProvider,
        mcp_bridge: MCPToolBridge,
        *,
        hard_safety_cap: int = 8,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> None:
        self.provider = provider
        self.mcp_bridge = mcp_bridge
        self.hard_safety_cap = hard_safety_cap
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def run(self, task_id: str, prompt: str, *, run_id: str | None = None) -> AgentRunResult:
        run_id = run_id or f"base-{task_id}-{uuid.uuid4().hex[:8]}"
        t_start = time.perf_counter()
        ledger = TranscriptLedger()
        tools = self.mcp_bridge.openai_tools()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
            {"role": "user", "content": f"[task_id={task_id}]\n{prompt}"},
        ]

        state = LoopState.PLAN
        steps_used = 0
        llm_calls = 0
        tool_calls = 0
        llm_retries = 0
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        cost_usd = 0.0
        final_report: FinalReport | None = None
        raw_output: str | None = None
        error_msg: str | None = None

        ledger.record(
            step=0,
            state=LoopState.PLAN,
            event_type="baseline_started",
            details={"task_id": task_id, "model": self.provider.model},
        )

        while steps_used < self.hard_safety_cap:
            steps_used += 1
            try:
                llm_resp = await self.provider.complete(
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
            except LLMProviderError as exc:
                llm_retries += exc.retries
                state = LoopState.FAILED
                error_msg = str(exc)
                ledger.record(
                    step=steps_used,
                    state=state,
                    event_type="llm_error",
                    details={"error": error_msg},
                )
                break

            llm_calls += 1
            llm_retries += llm_resp.retries
            prompt_tokens += llm_resp.usage.prompt_tokens
            completion_tokens += llm_resp.usage.completion_tokens
            total_tokens += llm_resp.usage.total_tokens
            cost_usd += llm_resp.usage.cost_usd

            ledger.record(
                step=steps_used,
                state=LoopState.PLAN,
                event_type="llm_response",
                latency_ms=llm_resp.latency_ms,
                details={
                    "tool_names": [tc.name for tc in llm_resp.tool_calls],
                    "tokens": llm_resp.usage.total_tokens,
                },
            )

            if llm_resp.tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": llm_resp.content or "",
                        "tool_calls": [
                            {
                                "id": tc.call_id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": tc.raw_arguments},
                            }
                            for tc in llm_resp.tool_calls
                        ],
                    }
                )
                aborted = False
                for tc in llm_resp.tool_calls:
                    # Naive json.loads with no coercion/repair
                    try:
                        args = json.loads(tc.raw_arguments or "{}")
                        if not isinstance(args, dict):
                            raise ValueError("Tool args not a JSON object")
                    except Exception as exc:
                        state = LoopState.FAILED
                        error_msg = f"Baseline crashed on tool arguments for {tc.name}: {exc}"
                        ledger.record(
                            step=steps_used,
                            state=state,
                            event_type="baseline_arg_crash",
                            details={"tool": tc.name, "error": error_msg},
                        )
                        aborted = True
                        break

                    # Naive single-shot MCP tool call with NO retry backoff and NO cycle detection
                    res = await self.mcp_bridge.call_tool(tc.name, args)
                    tool_calls += 1
                    ledger.record(
                        step=steps_used,
                        state=LoopState.TOOL_CALL,
                        event_type="baseline_tool_call",
                        latency_ms=res.latency_ms,
                        details={
                            "tool": tc.name,
                            "arguments": args,
                            "ok": res.ok,
                            "error_code": res.error_code,
                        },
                    )
                    if not res.ok and res.is_retryable:
                        state = LoopState.FAILED
                        error_msg = f"Baseline failed on unhandled transient tool error ({res.error_code}): {res.content_text[:200]}"
                        ledger.record(
                            step=steps_used,
                            state=state,
                            event_type="baseline_transient_failure",
                            details={"tool": tc.name, "error_code": res.error_code},
                        )
                        aborted = True
                        break

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.call_id,
                            "content": res.content_text,
                        }
                    )
                if aborted:
                    break
                continue

            # Naive final parse: strict json.loads only, zero repair loop
            raw_output = llm_resp.content or ""
            try:
                parsed = json.loads(raw_output.strip())
                final_report = FinalReport.model_validate(parsed)
                state = LoopState.FINALIZE
                ledger.record(
                    step=steps_used,
                    state=state,
                    event_type="baseline_finalized",
                    details={"verdict": final_report.verdict, "order_id": final_report.order_id},
                )
            except Exception as exc:
                state = LoopState.FAILED
                error_msg = f"Baseline unvalidated output (no schema repair): {exc}"
                ledger.record(
                    step=steps_used,
                    state=state,
                    event_type="baseline_schema_failure",
                    details={"error": error_msg[:260]},
                )
            break

        if final_report is None and state not in (LoopState.FAILED, LoopState.HALTED):
            state = LoopState.HALTED
            error_msg = f"Baseline hit safety cap ({self.hard_safety_cap} steps) without terminating (no cycle guard)."
            ledger.record(
                step=steps_used,
                state=state,
                event_type="baseline_loop_cap_exhausted",
                details={"hard_safety_cap": self.hard_safety_cap},
            )

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return AgentRunResult(
            run_id=run_id,
            task_id=task_id,
            mode="baseline",
            model=self.provider.model,
            final_state=state,
            completed=final_report is not None,
            valid_schema=final_report is not None,
            report=final_report,
            raw_output=raw_output,
            steps_used=steps_used,
            llm_calls=llm_calls,
            tool_calls=tool_calls,
            tool_retries=0,
            llm_retries=llm_retries,
            schema_repairs=0,
            arg_repairs=0,
            cycle_detections=0,
            total_latency_ms=round(elapsed_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost_usd=round(cost_usd, 8),
            error=error_msg,
            trace=ledger.to_list(),
        )
