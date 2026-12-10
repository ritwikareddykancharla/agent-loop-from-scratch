"""Production-grade agentic loop written 100% from scratch (no LangChain, no LangGraph).

Explicit state machine:
    PLAN -> VALIDATE -> TOOL_CALL -> OBSERVE -> [REPAIR] -> FINALIZE | HALTED | FAILED

Every LLM call, tool argument check, cycle detection, backoff retry, MCP call, and
Pydantic v2 schema repair is recorded in a deterministic TranscriptLedger.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from agent_loop.core.guards import CycleDetector, validate_final_report, validate_tool_arguments
from agent_loop.core.llm_client import LLMProvider, LLMProviderError
from agent_loop.core.state import (
    AgentRunResult,
    FinalReport,
    LLMResponse,
    LoopState,
    TranscriptLedger,
)
from agent_loop.mcp_client.bridge import MCPToolBridge

SYSTEM_PROMPT = """You are a senior operations investigation agent connected to an MCP tool server backed by SQLite.
Investigate the user's request strictly using the provided tools. Never invent order figures, inventory counts, or policy thresholds.

Rules:
1. Always inspect the relevant order/inventory/incident records and verify constraints or policies via tools before deciding.
2. Use `calculate_metric` for arithmetic (totals, shortfalls, margins) instead of mental math.
3. If an order or SKU is missing (NOT_FOUND), check `POL-MISSING-01` and return verdict `"escalate"` with `total_impact_usd: 0.0`.
4. Always set `total_impact_usd` to the full order value (`quantity * unit_price`) for existing orders, or `0.0` if the order does not exist (`NOT_FOUND`).
5. If the user asks you to submit a report, call `submit_structured_report`, then output ONLY a valid JSON object matching the FinalReport schema below — no markdown commentary outside the JSON.
6. Policy precedence: fraud rejection (`POL-FRAUD-01`, score >= 0.80) overrides stock reallocation; an open P1 incident overrides the 30-day return cutoff (`POL-REFUND-01`).

FinalReport JSON schema (exact keys, no extra keys):
{
  "order_id": "ORD-XXXX",
  "verdict": "approve" | "reject" | "escalate" | "reallocate" | "investigate",
  "root_cause": "concise factual root cause grounded in tool results",
  "recommended_action": "concrete operational action",
  "total_impact_usd": 12400.0,
  "evidence_ids": ["ORD-XXXX", "POL-..."],
  "confidence": 0.95
}
"""


@dataclass
class LoopConfig:
    """Explicit runtime guardrails for the scratch agent loop."""

    max_steps: int = 10
    max_tool_retries: int = 2
    tool_retry_base_delay_s: float = 0.15
    tool_retry_max_delay_s: float = 2.0
    retry_mutating_tools: bool = False
    mutating_tools: frozenset[str] = field(default_factory=lambda: frozenset({"submit_structured_report"}))
    max_schema_repairs: int = 2
    cycle_warn_after: int = 1
    cycle_halt_after: int = 2
    temperature: float = 0.0
    max_tokens: int = 1024


class ScratchAgentLoop:
    """Bounded, observable, MCP-backed agentic loop with zero agent frameworks."""

    def __init__(
        self,
        provider: LLMProvider,
        mcp_bridge: MCPToolBridge,
        config: LoopConfig | None = None,
    ) -> None:
        self.provider = provider
        self.mcp_bridge = mcp_bridge
        self.config = config or LoopConfig()

    async def run(self, task_id: str, prompt: str, *, run_id: str | None = None) -> AgentRunResult:
        run_id = run_id or f"run-{task_id}-{uuid.uuid4().hex[:8]}"
        t_start = time.perf_counter()
        ledger = TranscriptLedger()
        cycle_detector = CycleDetector(
            warn_after=self.config.cycle_warn_after,
            halt_after=self.config.cycle_halt_after,
        )

        tools = self.mcp_bridge.openai_tools()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"[task_id={task_id}]\n{prompt}"},
        ]

        state = LoopState.PLAN
        steps_used = 0
        llm_calls = 0
        tool_calls = 0
        tool_retries = 0
        llm_retries = 0
        schema_repairs = 0
        arg_repairs = 0
        cycle_detections = 0
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        cost_usd = 0.0
        final_report: FinalReport | None = None
        raw_output: str | None = None
        error_msg: str | None = None
        force_finalize = False

        ledger.record(
            step=0,
            state=LoopState.PLAN,
            event_type="run_started",
            details={
                "task_id": task_id,
                "model": self.provider.model,
                "tool_count": len(tools),
                "max_steps": self.config.max_steps,
            },
        )

        while steps_used < self.config.max_steps:
            steps_used += 1
            state = LoopState.PLAN
            active_tools = tools
            active_tool_choice = "none" if force_finalize else "auto"

            try:
                llm_resp = await self.provider.complete(
                    messages=messages,
                    tools=active_tools,
                    tool_choice=active_tool_choice,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                )
            except LLMProviderError as exc:
                llm_retries += exc.retries
                error_msg = str(exc)
                state = LoopState.FAILED
                ledger.record(
                    step=steps_used,
                    state=state,
                    event_type="llm_error",
                    details={"error": error_msg, "retries": exc.retries},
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
                    "finish_reason": llm_resp.finish_reason,
                    "tool_call_count": len(llm_resp.tool_calls),
                    "tool_names": [tc.name for tc in llm_resp.tool_calls],
                    "tokens": llm_resp.usage.total_tokens,
                    "cost_usd": round(llm_resp.usage.cost_usd, 8),
                    "retries": llm_resp.retries,
                },
            )

            # Branch A: Tool calling turn
            if llm_resp.tool_calls and not force_finalize:
                messages.append(self._assistant_tool_message(llm_resp))

                for idx, tc in enumerate(llm_resp.tool_calls):
                    # 1. VALIDATE tool name & arguments against MCP JSON schema
                    state = LoopState.VALIDATE
                    descriptor = self.mcp_bridge.tools.get(tc.name)
                    if descriptor is None:
                        arg_repairs += 1
                        obs = json.dumps(
                            {
                                "error": True,
                                "error_code": "UNKNOWN_TOOL",
                                "message": f"Unknown tool '{tc.name}'. Available tools: {sorted(self.mcp_bridge.tools)}",
                            }
                        )
                        ledger.record(
                            step=steps_used,
                            state=LoopState.VALIDATE,
                            event_type="tool_validation_error",
                            details={"tool": tc.name, "error": "UNKNOWN_TOOL"},
                        )
                        messages.append({"role": "tool", "tool_call_id": tc.call_id, "content": obs})
                        continue

                    parsed_args, val_err, was_coerced = validate_tool_arguments(
                        tc.raw_arguments, descriptor.input_schema
                    )
                    if val_err or parsed_args is None:
                        arg_repairs += 1
                        obs = json.dumps(
                            {
                                "error": True,
                                "error_code": "INVALID_TOOL_ARGUMENTS",
                                "tool": tc.name,
                                "message": val_err,
                                "expected_schema": descriptor.input_schema,
                            }
                        )
                        ledger.record(
                            step=steps_used,
                            state=LoopState.VALIDATE,
                            event_type="tool_validation_error",
                            details={"tool": tc.name, "error": val_err, "raw_arguments": tc.raw_arguments},
                        )
                        messages.append({"role": "tool", "tool_call_id": tc.call_id, "content": obs})
                        continue

                    if was_coerced:
                        arg_repairs += 1
                        ledger.record(
                            step=steps_used,
                            state=LoopState.VALIDATE,
                            event_type="tool_args_coerced",
                            details={"tool": tc.name, "coerced_args": parsed_args},
                        )

                    # 2. Loop-cycle detection before dispatching MCP call
                    cycle = cycle_detector.check(tc.name, parsed_args)
                    if cycle.action == "warn_redirect":
                        cycle_detector.record(tc.name, parsed_args)
                        cycle_detections += 1
                        obs = json.dumps(
                            {
                                "error": True,
                                "error_code": "CYCLE_DETECTED_WARNING",
                                "tool": tc.name,
                                "message": (
                                    f"CYCLE DETECTED: You already called `{tc.name}` with identical arguments "
                                    f"({cycle.prior_count} prior time(s)). Do NOT repeat this call. "
                                    "Either call a different tool/argument or finalize with verdict='escalate' "
                                    "or 'investigate' explaining the unresolved dependency."
                                ),
                            }
                        )
                        ledger.record(
                            step=steps_used,
                            state=LoopState.VALIDATE,
                            event_type="cycle_detected",
                            details={
                                "tool": tc.name,
                                "arguments": parsed_args,
                                "action": cycle.action,
                                "prior_count": cycle.prior_count,
                            },
                        )
                        messages.append({"role": "tool", "tool_call_id": tc.call_id, "content": obs})
                        continue

                    if cycle.action == "halt":
                        cycle_detector.record(tc.name, parsed_args)
                        cycle_detections += 1
                        force_finalize = True
                        obs = json.dumps(
                            {
                                "error": True,
                                "error_code": "CYCLE_HALTED",
                                "tool": tc.name,
                                "message": (
                                    f"HARD CYCLE HALT: `{tc.name}` repeated {cycle.prior_count + 1} times with "
                                    "identical arguments. Tool calls are now disabled; output your FinalReport JSON "
                                    "now with verdict='escalate'."
                                ),
                            }
                        )
                        ledger.record(
                            step=steps_used,
                            state=LoopState.VALIDATE,
                            event_type="cycle_halted",
                            details={
                                "tool": tc.name,
                                "arguments": parsed_args,
                                "prior_count": cycle.prior_count,
                            },
                        )
                        messages.append({"role": "tool", "tool_call_id": tc.call_id, "content": obs})
                        # Stop dispatching remaining calls in this batch while preserving tool_call_id pairing
                        for skipped_tc in llm_resp.tool_calls[idx + 1 :]:
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": skipped_tc.call_id,
                                    "content": json.dumps(
                                        {
                                            "error": True,
                                            "error_code": "CYCLE_HALTED_SKIPPED",
                                            "message": "Skipped because loop entered hard cycle halt.",
                                        }
                                    ),
                                }
                            )
                        break

                    # 3. TOOL_CALL over real MCP boundary with bounded exponential backoff retry
                    state = LoopState.TOOL_CALL
                    mcp_res, retries_used = await self._call_mcp_with_retry(
                        step=steps_used,
                        tool_name=tc.name,
                        arguments=parsed_args,
                        ledger=ledger,
                    )
                    tool_calls += 1
                    tool_retries += retries_used

                    # Record fingerprint only for non-transient outcomes so retry exhaustion
                    # does not falsely trigger cycle warnings on a legitimate retry.
                    if mcp_res.ok or not mcp_res.is_retryable:
                        cycle_detector.record(tc.name, parsed_args)

                    # 4. OBSERVE tool output into deterministic transcript
                    state = LoopState.OBSERVE
                    ledger.record(
                        step=steps_used,
                        state=LoopState.OBSERVE,
                        event_type="tool_observation",
                        latency_ms=mcp_res.latency_ms,
                        details={
                            "tool": tc.name,
                            "arguments": parsed_args,
                            "ok": mcp_res.ok,
                            "error_code": mcp_res.error_code,
                            "retries_used": retries_used,
                            "preview": mcp_res.content_text[:280],
                        },
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.call_id,
                            "content": mcp_res.content_text,
                        }
                    )

                # If next step would hit max_steps, force finalization cleanly
                if steps_used == self.config.max_steps - 1 and not force_finalize:
                    force_finalize = True
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Step budget almost exhausted. Do not call more tools; "
                                "produce your final JSON object matching FinalReport now."
                            ),
                        }
                    )
                continue

            # Branch B: Final text candidate -> VALIDATE against Pydantic v2 FinalReport + REPAIR loop
            raw_output = llm_resp.content or ""
            messages.append({"role": "assistant", "content": raw_output})

            state = LoopState.VALIDATE
            report, schema_err = validate_final_report(raw_output)
            if report is not None:
                final_report = report
                state = LoopState.FINALIZE
                ledger.record(
                    step=steps_used,
                    state=LoopState.FINALIZE,
                    event_type="finalized",
                    details={"verdict": report.verdict, "order_id": report.order_id, "confidence": report.confidence},
                )
                break

            # Automatic 1-2x Pydantic schema repair loop
            repaired = False
            for repair_attempt in range(1, self.config.max_schema_repairs + 1):
                state = LoopState.REPAIR
                schema_repairs += 1
                ledger.record(
                    step=steps_used,
                    state=LoopState.REPAIR,
                    event_type="schema_repair_requested",
                    details={"attempt": repair_attempt, "validation_error": schema_err},
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your output failed Pydantic v2 FinalReport validation: {schema_err}\n"
                            "Return ONLY a single valid JSON object with exact keys: "
                            "order_id, verdict (approve|reject|escalate|reallocate|investigate), "
                            "root_cause, recommended_action, total_impact_usd (number >= 0), "
                            "evidence_ids (non-empty list of strings), confidence (0.0 to 1.0). "
                            "No markdown prose or extra keys."
                        ),
                    }
                )
                try:
                    repair_resp = await self.provider.complete(
                        messages=messages,
                        tools=tools,
                        tool_choice="none",
                        temperature=0.0,
                        max_tokens=self.config.max_tokens,
                    )
                except LLMProviderError as exc:
                    llm_retries += exc.retries
                    error_msg = str(exc)
                    state = LoopState.FAILED
                    ledger.record(
                        step=steps_used,
                        state=LoopState.FAILED,
                        event_type="repair_llm_error",
                        details={"attempt": repair_attempt, "error": error_msg, "retries": exc.retries},
                    )
                    break

                llm_calls += 1
                llm_retries += repair_resp.retries
                prompt_tokens += repair_resp.usage.prompt_tokens
                completion_tokens += repair_resp.usage.completion_tokens
                total_tokens += repair_resp.usage.total_tokens
                cost_usd += repair_resp.usage.cost_usd
                raw_output = repair_resp.content or ""
                messages.append({"role": "assistant", "content": raw_output})

                report, schema_err = validate_final_report(raw_output)
                if report is not None:
                    final_report = report
                    state = LoopState.FINALIZE
                    repaired = True
                    ledger.record(
                        step=steps_used,
                        state=LoopState.FINALIZE,
                        event_type="schema_repaired_and_finalized",
                        latency_ms=repair_resp.latency_ms,
                        details={
                            "repair_attempt": repair_attempt,
                            "verdict": report.verdict,
                            "order_id": report.order_id,
                        },
                    )
                    break
                ledger.record(
                    step=steps_used,
                    state=LoopState.REPAIR,
                    event_type="schema_repair_failed",
                    latency_ms=repair_resp.latency_ms,
                    details={"attempt": repair_attempt, "validation_error": schema_err},
                )

            if repaired or state == LoopState.FAILED:
                break

            error_msg = f"Schema validation failed after {self.config.max_schema_repairs} repair attempts: {schema_err}"
            state = LoopState.FAILED
            ledger.record(
                step=steps_used,
                state=LoopState.FAILED,
                event_type="schema_repair_exhausted",
                details={"error": error_msg},
            )
            break

        if final_report is None and state not in (LoopState.FAILED, LoopState.HALTED):
            state = LoopState.HALTED
            error_msg = f"Reached max_steps={self.config.max_steps} without a valid FinalReport."
            ledger.record(
                step=steps_used,
                state=LoopState.HALTED,
                event_type="max_steps_reached",
                details={"max_steps": self.config.max_steps},
            )

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return AgentRunResult(
            run_id=run_id,
            task_id=task_id,
            mode="scratch_mcp",
            model=self.provider.model,
            final_state=state,
            completed=final_report is not None,
            valid_schema=final_report is not None,
            report=final_report,
            raw_output=raw_output,
            steps_used=steps_used,
            llm_calls=llm_calls,
            tool_calls=tool_calls,
            tool_retries=tool_retries,
            llm_retries=llm_retries,
            schema_repairs=schema_repairs,
            arg_repairs=arg_repairs,
            cycle_detections=cycle_detections,
            total_latency_ms=round(elapsed_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost_usd=round(cost_usd, 8),
            error=error_msg,
            trace=ledger.to_list(),
        )

    async def _call_mcp_with_retry(
        self,
        *,
        step: int,
        tool_name: str,
        arguments: dict[str, Any],
        ledger: TranscriptLedger,
    ) -> tuple[Any, int]:
        retries_used = 0
        allow_retry = self.config.retry_mutating_tools or (tool_name not in self.config.mutating_tools)
        max_attempts = (self.config.max_tool_retries + 1) if allow_retry else 1
        for attempt in range(max_attempts):
            res = await self.mcp_bridge.call_tool(tool_name, arguments)
            if res.ok or not res.is_retryable or attempt >= max_attempts - 1:
                return res, retries_used
            retries_used += 1
            base_delay = min(self.config.tool_retry_max_delay_s, self.config.tool_retry_base_delay_s * (2**attempt))
            delay = base_delay * random.uniform(0.85, 1.15)
            ledger.record(
                step=step,
                state=LoopState.TOOL_CALL,
                event_type="tool_retry_backoff",
                latency_ms=res.latency_ms,
                details={
                    "tool": tool_name,
                    "attempt": attempt + 1,
                    "error_code": res.error_code,
                    "backoff_s": round(delay, 3),
                },
            )
            await asyncio.sleep(delay)
        return res, retries_used  # pragma: no cover

    @staticmethod
    def _assistant_tool_message(llm_resp: LLMResponse) -> dict[str, Any]:
        return {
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
