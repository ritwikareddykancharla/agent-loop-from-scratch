"""Explicit state-machine types, Pydantic v2 structured output schema, and deterministic transcript ledger."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class LoopState(StrEnum):
    """Explicit states of the scratch agent loop."""

    PLAN = "PLAN"
    VALIDATE = "VALIDATE"
    TOOL_CALL = "TOOL_CALL"
    OBSERVE = "OBSERVE"
    REPAIR = "REPAIR"
    FINALIZE = "FINALIZE"
    HALTED = "HALTED"
    FAILED = "FAILED"


class FinalReport(BaseModel):
    """Strict Pydantic v2 structured output contract required at FINALIZE."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(min_length=1, description="Order identifier investigated (e.g. ORD-1001)")
    verdict: Literal["approve", "reject", "escalate", "reallocate", "investigate"] = Field(
        description="Final operational decision"
    )
    root_cause: str = Field(min_length=5, description="Concise root cause grounded in tool observations")
    recommended_action: str = Field(min_length=5, description="Concrete next operational step")
    total_impact_usd: float = Field(ge=0.0, description="Financial exposure or order value in USD")
    evidence_ids: list[str] = Field(
        min_length=1,
        description="IDs cited from tool results (order_id, policy_code, incident_id, warehouse_id, or report_id)",
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Calibrated confidence between 0.0 and 1.0")


@dataclass
class ToolCallRequest:
    """Normalized OpenAI-format tool call emitted by an LLM."""

    call_id: str
    name: str
    raw_arguments: str


@dataclass
class UsageMetrics:
    """Token and USD cost accounting captured from provider responses."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class LLMResponse:
    """Normalized chat completion response from an LLM provider."""

    content: str | None
    tool_calls: list[ToolCallRequest]
    finish_reason: str | None
    usage: UsageMetrics
    latency_ms: float
    retries: int = 0
    raw_message: dict[str, Any] = field(default_factory=dict)


@dataclass
class TraceEvent:
    """Single immutable entry in the deterministic transcript ledger."""

    seq: int
    step: int
    state: LoopState
    event_type: str
    timestamp: str
    latency_ms: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "step": self.step,
            "state": self.state.value,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "latency_ms": round(self.latency_ms, 2),
            "details": self.details,
        }


class TranscriptLedger:
    """Deterministic append-only event log recording every state transition and tool/LLM interaction."""

    def __init__(self) -> None:
        self._events: list[TraceEvent] = []

    def record(
        self,
        *,
        step: int,
        state: LoopState,
        event_type: str,
        details: dict[str, Any] | None = None,
        latency_ms: float = 0.0,
    ) -> TraceEvent:
        ev = TraceEvent(
            seq=len(self._events) + 1,
            step=step,
            state=state,
            event_type=event_type,
            timestamp=datetime.now(UTC).isoformat(),
            latency_ms=latency_ms,
            details=details or {},
        )
        self._events.append(ev)
        return ev

    @property
    def events(self) -> list[TraceEvent]:
        return list(self._events)

    def to_list(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self._events]


@dataclass
class AgentRunResult:
    """Complete verifiable record of one agent execution."""

    run_id: str
    task_id: str
    mode: str  # "scratch_mcp" | "baseline"
    model: str
    final_state: LoopState
    completed: bool
    valid_schema: bool
    report: FinalReport | None
    raw_output: str | None
    steps_used: int
    llm_calls: int
    tool_calls: int
    tool_retries: int
    llm_retries: int
    schema_repairs: int
    arg_repairs: int
    cycle_detections: int
    total_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    error: str | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "task_id": self.task_id,
            "mode": self.mode,
            "model": self.model,
            "final_state": self.final_state.value,
            "completed": self.completed,
            "valid_schema": self.valid_schema,
            "report": self.report.model_dump() if self.report else None,
            "raw_output": self.raw_output,
            "steps_used": self.steps_used,
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "tool_retries": self.tool_retries,
            "llm_retries": self.llm_retries,
            "schema_repairs": self.schema_repairs,
            "arg_repairs": self.arg_repairs,
            "cycle_detections": self.cycle_detections,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "error": self.error,
            "trace": self.trace,
        }
