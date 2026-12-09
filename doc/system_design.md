# System Design — `agent-loop-from-scratch`

## 1. Design Goal

Frameworks such as LangChain, LangGraph, CrewAI, and AutoGen bundle an HTTP client, a `while` loop, JSON parsing, retry logic, and tool dispatch behind deep abstraction layers. When a production agent enters an infinite polling loop, drops a closing brace in a tool argument, hits a 429 rate limit, or wraps its final JSON in prose, those abstractions obscure the exact failure point.

`agent-loop-from-scratch` implements the entire agentic runtime in ~300 lines of plain Python ([src/agent_loop/core/loop.py](../src/agent_loop/core/loop.py)) over two standard boundaries:

1. **Raw OpenAI-compatible HTTP (`httpx`)** to Hugging Face Inference Router (`https://router.huggingface.co/v1/chat/completions`), using native `tools` / `tool_calls` and reading provider-reported `usage.cost`.
2. **Real Model Context Protocol (`mcp` official Python SDK)** via `MCPServer` + `Client`/`ClientSession` (JSON-RPC 2.0 over either stdio subprocess or in-memory streams).

## 2. Explicit State Machine

Every run executes a deterministic finite state machine defined in [src/agent_loop/core/state.py](../src/agent_loop/core/state.py):

```
                    ┌──────────────────────────────────────────┐
                    ▼                                          │
[start] ──► PLAN ──(tool_calls)──► VALIDATE ──► TOOL_CALL ──► OBSERVE
              │                       │  │          │
              │                       │  │          └─ retryable error ──► exponential backoff (<= 2x)
              │                       │  └─ cycle_count >= halt_after ──► HALTED (force_finalize)
              │                       └─ bad JSON / schema / cycle_warn ──► tool error observation
              │
              └──(final text)──► VALIDATE (Pydantic v2 FinalReport)
                                    │          │
                                    │          └─ ValidationError ──► REPAIR (1-2x) ──┐
                                    │                                                  │
                                    ▼                                                  ▼
                                 FINALIZE ◄─────────────────────────────────────── (valid)
                                    │
                                    └─ exhausted repairs / hard LLM error ──► FAILED
```

### State Transition Contracts

| State | Responsibility | Guardrail Enforced |
|---|---|---|
| `PLAN` | Issue Chat Completions call with discovered MCP `tools[]`. | Hard `max_steps` cap (`10`); on `step == max_steps - 1`, disables tools (`tool_choice="none"`) to force clean finalization. HTTP 429/5xx retried with bounded exponential backoff + jitter (`max_retries=3`). |
| `VALIDATE` | Parse & validate LLM tool arguments against MCP `input_schema`; run `CycleDetector`. | Strips accidental markdown fences, safely coerces stringified ints/floats (e.g., `"5"` → `5`), rejects missing required keys or truncated JSON as structured `INVALID_TOOL_ARGUMENTS` observations rather than raising. |
| `TOOL_CALL` | Invoke `session.call_tool(name, args)` across the MCP JSON-RPC 2.0 boundary. | Bounded exponential backoff (`max_tool_retries=2`, `0.15s`, `0.30s`) on retryable errors (`TRANSIENT_503`, `MCP_TRANSPORT_ERROR`). Non-retryable errors (`NOT_FOUND`, `INVALID_INPUT`) pass immediately to `OBSERVE`. |
| `OBSERVE` | Append canonical `role: "tool"` message and immutable `TraceEvent` to `TranscriptLedger`. | Truncated preview logged alongside exact latency, retry count, and error code. |
| `REPAIR` | Triggered only when final assistant text fails `FinalReport.model_validate()`. | Up to `max_schema_repairs=2` tool-disabled turns feeding the exact Pydantic v2 `ValidationError` back to the LLM without re-executing tools. |
| `FINALIZE` | Run succeeded with a strictly validated `FinalReport` (`extra="forbid"`). | Persists complete `AgentRunResult` including token/USD totals and full `TranscriptLedger`. |
| `HALTED` / `FAILED` | Clean bounded termination when step budget, cycle limit, or retries are exhausted. | Never loops indefinitely; always returns a structured error and full partial ledger. |

## 3. Loop-Cycle Detection

In [src/agent_loop/core/guards.py](../src/agent_loop/core/guards.py), `CycleDetector` hashes each proposed tool call canonically:

```python
fingerprint = sha256(json.dumps({"tool": tool_name, "args": arguments}, sort_keys=True))[:16]
```

- **1st occurrence (`prior == 0`)**: `allow` — dispatched to MCP.
- **2nd identical call (`prior == 1`)**: `warn_redirect` — MCP is **not** called; the loop injects a `CYCLE_DETECTED_WARNING` tool observation directing the LLM to switch tools or escalate.
- **3rd identical call (`prior >= 2`)**: `halt` — logs `CYCLE_HALTED`, sets `force_finalize=True` (`tool_choice="none"`), and forces immediate finalization.

This breaks polling traps (such as benchmark task `F04`, where `search_records` returns `PENDING_SYNC` with a lure to repeat identical arguments) without burning the entire step budget.

## 4. Real MCP Tool Boundary & SQLite Domain

[src/agent_loop/mcp_server/server.py](../src/agent_loop/mcp_server/server.py) instantiates `MCPServer("ops-investigation-mcp")` from the official `mcp` SDK and exposes 6 typed tools over a seeded SQLite database (`orders`, `inventory`, `policies`, `incidents`, `reports`):

1. `search_records(entity, query, limit=10)`
2. `get_record_detail(entity, record_id)`
3. `check_policy(policy_code, value=None)`
4. `calculate_metric(operation, values)`
5. `verify_constraint(order_id, constraint_type)`
6. `submit_structured_report(task_id, order_id, verdict, confidence, recommended_action, evidence_ids, total_impact_usd)`

[src/agent_loop/mcp_client/bridge.py](../src/agent_loop/mcp_client/bridge.py) connects to the server using `mcp.Client(server)` (in-memory JSON-RPC 2.0 streams) or `mcp.client.stdio.stdio_client(StdioServerParameters(...))` (real subprocess over stdin/stdout), discovers tool schemas via `list_tools()`, and converts them directly to OpenAI-format `tools[]`.

## 5. Failure Modes & Mitigations

| Failure Mode | Baseline Behavior | Scratch MCP Loop Behavior |
|---|---|---|
| Transient MCP tool 503/timeout (`F01`, `F02`) | Fails immediately on step 1 | Retries with exponential backoff (up to 2x); completes cleanly |
| Mid-stream truncated tool JSON (`F03`) | Crashes inside `json.loads()` | `VALIDATE` catches JSON error, emits `INVALID_TOOL_ARGUMENTS` + schema; LLM repairs on next step |
| Infinite polling trap (`F04`) | Polls until hitting step cutoff without valid output | `CycleDetector` warns on repeat 2, halts on repeat 3, forces clean escalation |
| Missing record (`F05`, `ORD-9999`) | Risks hallucination or unvalidated prose | `NOT_FOUND` -> `POL-MISSING-01` -> Pydantic-validated `verdict="escalate"`, `$0.00` impact |
| Prose-wrapped / malformed final JSON | Strict `json.loads()` fails (`valid_schema=False`) | Fence extraction + up to 2x `REPAIR` turns with exact Pydantic `ValidationError` |
| Upstream HF Router 429 / 5xx | Propagated failure | `HFRouterClient` honors `Retry-After` or bounded exponential backoff with jitter |

## 6. Deterministic Transcript Ledger

Every state transition appends a monotonically sequenced `TraceEvent(seq, step, state, event_type, timestamp, latency_ms, details)` to `TranscriptLedger`. Benchmark runs serialize the full ledger per run into `bench/results/live_traces.jsonl`, which the FastAPI UI renders step-by-step without any external observability SaaS.
