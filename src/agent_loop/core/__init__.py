"""Core scratch agent loop primitives."""

from agent_loop.core.baseline import BaselineAgentLoop
from agent_loop.core.guards import CycleDetector, validate_final_report, validate_tool_arguments
from agent_loop.core.llm_client import (
    HFRouterClient,
    LLMProvider,
    LLMProviderError,
    ScriptedLLMProvider,
)
from agent_loop.core.loop import LoopConfig, ScratchAgentLoop
from agent_loop.core.state import (
    AgentRunResult,
    FinalReport,
    LLMResponse,
    LoopState,
    ToolCallRequest,
    TraceEvent,
    TranscriptLedger,
    UsageMetrics,
)

__all__ = [
    "AgentRunResult",
    "BaselineAgentLoop",
    "CycleDetector",
    "FinalReport",
    "HFRouterClient",
    "LLMProvider",
    "LLMProviderError",
    "LLMResponse",
    "LoopConfig",
    "LoopState",
    "ScratchAgentLoop",
    "ScriptedLLMProvider",
    "ToolCallRequest",
    "TraceEvent",
    "TranscriptLedger",
    "UsageMetrics",
    "validate_final_report",
    "validate_tool_arguments",
]
