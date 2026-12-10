# System Design — `agent-loop-from-scratch`

## 1. Design Goal

Agent frameworks such as LangChain, LangGraph, CrewAI, and AutoGen package an HTTP client, a control loop, argument parsing, retry handling, and tool dispatch behind layered abstractions. When an agent hits an HTTP 429, emits truncated tool JSON, retries a non-idempotent write, or loops on an unchanged query, debugging requires tracing through callback wrappers and middleware.

`agent-loop-from-scratch` implements an explicitly labelled agentic control loop in plain Python ([src/agent_loop/core/loop.py](../src/agent_loop/core/loop.py)) over two standard protocol boundaries:

1. **Raw OpenAI-compatible HTTP (`httpx`)** to Hugging Face Inference Router (`https://router.huggingface.co/v1/chat/completions`), using native `tools` / `tool_calls` and reading provider-reported `usage.cost`.
2. **Real Model Context Protocol (`mcp` official Python SDK)** via `MCPServer` + `Client`/`ClientSession` (JSON-RPC 2.0 over either in-memory streams or a stdio subprocess).

## 2. Explicitly Labelled Phase Loop

> **Implementation honesty:** `ScratchAgentLoop.run()` is an explicitly labelled control-flow loop (`while steps_used < max_steps` with a tool-call branch and a finalization/repair branch) that tags every ledger event with a `LoopState` enum value ([src/agent_loop/core/state.py](../src/agent_loop/core/state.py)), rather than a formal transition-table FSM enforcing runtime illegal-transition assertions.

```text
                    ┌──────────────────────────────────────────────────────────┐
                    ▼                                                          │
[start] ──► PLAN ──(tool_calls)──► VALIDATE ──► TOOL_CALL ──► OBSERVE ─────────┘
              │                       │  │          │
              │                       │  │          └─ retryable error (read-only tools)
              │                       │  │               ──► capped backoff + ±15% jitter (<= 2x)
              │                       │  └─ cycle_count >= halt_after
              │                       │       ──► log VALIDATE/cycle_halted, skip rest of batch,
              │                       │           set force_finalize=True (tool_choice="none")
              │                       └─ unknown tool / bad JSON / schema / cycle_warn
              │                            ──► structured tool error observation
              │
              └──(final text)──► VALIDATE (Pydantic v2 FinalReport)
                                    │          │
                                    │          └─ ValidationError ──► REPAIR (<= 2x, tool_choice="none")
                                    │                                       │
                                    ▼                                       ▼
                                 FINALIZE ◄──────────────────────────── (valid)
                                    │
                                    ├─ exhausted repairs / LLMProviderError ──► FAILED
                                    └─ max_steps exhausted without report   ──► HALTED (terminal)
```

### Phase Transition Contracts

| Phase (`LoopState`) | Responsibility | Exact Runtime Behavior & Bounds |
|---|---|---|
| `PLAN` | Issue Chat Completions call with discovered MCP `tools[]`. | `max_steps=10` bounds planning turns (with up to `max_schema_repairs=2` repair turns, the true LLM call ceiling is **12 calls**). When `force_finalize=True` (triggered at `step == max_steps - 1` or on hard cycle halt), `tools` remain attached while `tool_choice="none"` is explicitly sent so prior `tool_calls` in history stay schema-valid. `HFRouterClient` retries HTTP 429/5xx and transport errors up to `max_retries=3`, honors numeric or HTTP-date `Retry-After` capped at `max_delay_s=8.0s` (or falls back to exponential backoff with `0–0.25s` jitter), and wraps malformed 200 JSON / missing `choices` in `LLMProviderError`. |
| `VALIDATE` | Parse & validate tool arguments against MCP `input_schema`; evaluate `CycleDetector`. | Strips accidental markdown fences around JSON args, safely coerces stringified ints/floats/arrays (e.g., `"5"` → `5`), and rejects missing required keys or truncated JSON as `INVALID_TOOL_ARGUMENTS` observations. `arg_repairs` counts each distinct validation intervention once (no double-counting when coercion precedes rejection). |
| `TOOL_CALL` | Invoke `session.call_tool(name, args)` across MCP JSON-RPC 2.0 with a per-call timeout (`tool_timeout_s=30.0s`). | Read-only tools retry retryable errors (`TRANSIENT_503`, `MCP_TOOL_TIMEOUT`, `MCP_TRANSPORT_ERROR`) up to `max_tool_retries=2` with capped backoff (`tool_retry_max_delay_s=2.0s`) and `±15%` jitter. Mutating tools (`submit_structured_report`) are **not** auto-retried by default (`retry_mutating_tools=False`). Unexpected protocol/runtime exceptions map to non-retryable `MCP_PROTOCOL_ERROR`. |
| `OBSERVE` | Append tool payload to `messages` and record a `TraceEvent` (`tool_observation`) in `TranscriptLedger`. | Records exact latency, retry count, error code, and a 280-char preview. *(Limitation: full raw payload is appended to `messages` without context compaction.)* |
| `REPAIR` | Triggered when final assistant text fails `FinalReport.model_validate()`. | Up to `max_schema_repairs=2` turns (`tools=tools, tool_choice="none"`) feeding exact Pydantic v2 `ValidationError` details back to the LLM without executing tools. Both failed repair attempts (`schema_repair_failed`) and provider errors (`repair_llm_error`) are recorded in the ledger. |
| `FINALIZE` | Terminal success state after `FinalReport` passes `ConfigDict(extra="forbid")`. | Returns `AgentRunResult` with token/USD totals and full `TranscriptLedger`. |
| `HALTED` | Terminal budget-exhaustion state (single unambiguous meaning). | Reached only if `max_steps` is exhausted without producing a valid `FinalReport`. |
| `FAILED` | Terminal error state. | Reached on unrecoverable `LLMProviderError` or exhausted schema repair attempts. |

## 3. Exact-Repeat Loop Guard (`CycleDetector`)

In [src/agent_loop/core/guards.py](../src/agent_loop/core/guards.py), `CycleDetector` hashes each tool call canonically:

```python
fingerprint = sha256(json.dumps({"tool": tool_name, "args": arguments}, sort_keys=True, separators=(",", ":")))[:16]
```

- **Decoupled from transient retry exhaustion:** `check()` runs before dispatch, while `record()` runs only after non-transient tool completion (`mcp_res.ok or not mcp_res.is_retryable`). If a tool exhausts retries on `TRANSIENT_503` and the model legitimately re-issues the call on the next turn, it is **not** falsely penalized as a polling cycle.
- **1st occurrence (`prior == 0`):** `allow` — dispatched to MCP.
- **2nd identical call (`prior == 1`):** `warn_redirect` — MCP is not called; `CYCLE_DETECTED_WARNING` is injected as the tool observation.
- **3rd identical call (`prior >= 2`):** `halt` — logs `VALIDATE / cycle_halted`, sets `force_finalize=True`, skips any remaining tool calls in the same assistant batch (emitting paired `CYCLE_HALTED_SKIPPED` observations so OpenAI `tool_call_id` ordering stays valid), and forces finalization on the next turn with `tool_choice="none"`.

**Known limitations of exact-match fingerprinting:**
- Catches direct repeats (`A -> A`) and exact oscillating loops (`A -> B -> A -> B`), but **does not** catch parameter-drifting loops (e.g., `limit=10 -> 11 -> 12`), which fall back to `max_steps`.
- Blocks legitimate re-reads after an intermediate mutation or true async status polling unless extended with a state-version or mutation-epoch key.

## 4. Real MCP Tool Boundary & SQLite Domain

[src/agent_loop/mcp_server/server.py](../src/agent_loop/mcp_server/server.py) exposes `MCPServer("ops-investigation-mcp")` backed by SQLite (`orders`, `inventory`, `policies`, `incidents`, `reports`) with 6 typed tools: `search_records`, `get_record_detail`, `check_policy`, `calculate_metric`, `verify_constraint`, and `submit_structured_report`.

- **In-memory vs. stdio subprocess:** [src/agent_loop/mcp_client/bridge.py](../src/agent_loop/mcp_client/bridge.py) supports both `mcp.Client(server)` (used by the benchmark harness so `FaultInjector` rules can run in-process) and `stdio_client(StdioServerParameters(...))` (verified in `tests/integration/test_mcp_protocol.py` over `python -m agent_loop.mcp_server`).
- **Write-before-validate caveat:** `submit_structured_report` writes directly to SQLite using deterministic upsert keys (`RPT-{task_id}-{order_id}`, `INSERT OR REPLACE`). Because `FinalReport` validation runs on the final assistant text *after* tool execution, a subsequent `REPAIR` turn could theoretically produce a verdict that diverges from the already-persisted row. In production, persistence should either happen post-validation in the orchestrator or use a two-phase commit / outbox pattern.

## 5. Failure Modes: Recorded Live Data vs. Offline Verification

| Failure Mode | Recorded Baseline Behavior (`results.json`) | Recorded Scratch Behavior (`results.json`) | Live vs. Offline Evidence |
|---|---|---|---|
| Transient MCP tool 503 (`F01`, `F02`) | Hard-aborts on step 1 (`FAILED`, `baseline_transient_failure`) | Retries with backoff (`tool_retries=2` each); passes | **Live** (synthetic `FaultInjector`) + unit test |
| Truncated tool arg JSON (`F03`) | Crashes inside `json.loads()` on step 1 (`FAILED`) | `VALIDATE` emits `INVALID_TOOL_ARGUMENTS` + schema; LLM repairs on step 2 (`arg_repairs=1`) | **Live** (symmetric wire fault) + unit test |
| Polling trap (`F04`, `PENDING_SYNC`) | Made 2 identical `search_records` calls, then escalated on step 3 (**PASS**) | Blocked 2nd identical MCP call via `cycle_detected` (`warn_redirect`), escalated on step 3 (**PASS**) | **Live** (`warn_redirect` fired; hard `cycle_halted` verified in unit tests only) |
| Missing record (`F05`, `ORD-9999`) | Looked up `POL-MISSING-01`, produced valid schema with `verdict="investigate"` (**FAIL**) | Looked up `POL-MISSING-01`, returned `verdict="escalate"`, `$0.00` (**PASS**) | **Live** (driven by prompt rule 3, not a runtime guard) |
| Malformed / prose-wrapped final JSON | Failed on `T02` (`root_cause="None"` < 5 chars; no repair loop) | Passed `T02` first-shot (`schema_repairs=0`); `REPAIR` loop did **not** fire live | **Offline unit tests only** (`test_scratch_loop_repairs_pydantic_schema_and_malformed_tool_args`) |
| Upstream HF Router 429 / 5xx & malformed 200 | Propagated failure | Bounded backoff + jitter + capped `Retry-After`; malformed 200 wrapped in `LLMProviderError` | **Offline integration tests only** (`llm_retries=0` live) |
| Hung MCP tool call | Hangs indefinitely | 30s `asyncio.wait_for` timeout (`MCP_TOOL_TIMEOUT`, retryable for read-only tools) | **Post-review hardening** (unit-tested) |

## 6. Methodological Caveats (Threats to Validity)

1. **Prompt confound:** `ScratchAgentLoop` uses a structured 6-rule prompt with a worked JSON example, while `BaselineAgentLoop` uses a 1-sentence prompt. On `T02`, `T09`, `T23`, and `F05`, zero runtime guards fired in the Scratch arm. A 2×2 prompt × loop ablation at `k >= 5` repeats (plus an error-passthrough baseline) is needed to separate prompt gains from guardrail gains.
2. **Single live run (`n=1`):** Latency differences (`16,169 ms` vs. `15,180 ms` p50) reflect external router variance rather than architectural speedup.
3. **Unequal step caps:** Benchmark configured Baseline with `hard_safety_cap=6` and Scratch with `max_steps=10` (neither cap was reached; max steps observed was 4).
4. **In-memory transcript ledger:** `TranscriptLedger` accumulates events in RAM and writes JSONL after `run()` completes; incremental streaming flush would be required to survive process crashes.

## 7. Trade-offs vs. Production Orchestrators (LangGraph / Temporal)

This repository optimizes for **transparency, zero framework lock-in, and debuggability** on short-horizon single-agent workflows. Adopt a full orchestrator (LangGraph, Temporal, Restate) when you need:

- Durable state checkpointing and worker crash recovery
- Human-in-the-loop pause/approval before side-effecting tool calls
- Exactly-once workflow execution with transactional outbox guarantees
- Token streaming, cancellation propagation, and run-level wall-clock/token budgets
- Parallel tool fan-out, context compaction, or multi-agent graphs
