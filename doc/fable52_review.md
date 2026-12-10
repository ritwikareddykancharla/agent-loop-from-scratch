# Claude Fable 5.2 (`claude-fable-5-2[1m]`) — Staff SWE / AI Hiring Manager Review

> Reviewer persona: Staff SWE / AI Hiring Manager (Anthropic, Stripe, Uber) evaluating `agent-loop-from-scratch` for Senior/Staff SWE – AI Systems roles.
> Pass 1 covers the pre-upgrade repository (`README.md`, `doc/system_design.md`, `bench/results/results.json`, `bench/results/live_traces.jsonl`, `src/agent_loop/`, and `ui/index.html`).

---

## Pass 1 — Initial Ruthless Review

# Review: `agent-loop-from-scratch` (Senior/Staff SWE, AI Systems)

Grounded in the repo itself, not only the excerpts; I read the code and the 60 recorded traces but did not run the tests or the benchmark. Your pasted `results.json` excerpt has `meta` and `notable_tasks` keys, but the real file has top-level `model` and `tasks`, which is what the UI reads.

## Overall Hiring Signal & Brutal First Impression

**Docs + Rigor: 4.5/10. UI: 4/10. Signal as-is: Lean No Hire at Staff, borderline at Senior.**

The code is clean and typed, and the traces are real and committed. The problem is the headline: "76.7% → 100%" is presented as evidence for the guardrails, and the repo's own data does not support that.

- **The normal-task delta is not from guards.** On all three normal tasks the baseline failed (`T02`, `T09`, `T23`), the scratch run shows retries, arg repairs, schema repairs and cycles all at 0.
- **The headline features never fired live.** `REPAIR` ran 0 times, fence extraction 0 times (every final output in both modes was bare JSON), cycle halt 0 times, forced finalize 0 times (max 4 steps against a cap of 10).
- **The docs contradict the data in places.** A reviewer who finds one such contradiction stops trusting the rest.

The fix is mostly honesty and one ablation, not more features.

## Critical Technical & Documentation Findings

1. **"~300 lines" is false.** `doc/system_design.md` §1 says ~300; `loop.py` is 516 lines. README says `bridge.py` is 152 lines; it is 173. Fix: remove line counts or generate them in CI.

2. **`tool_choice="none"` is never sent.** `loop.py:129-136` sets `active_tools=None` and then passes `tool_choice=None`; `llm_client.py:86-89` only sets `tool_choice` when tools are present. Tools are omitted, not disabled, while history still contains `tool_calls`. Fix: keep `tools` and send `tool_choice="none"`, or correct README, §2 and §3.

3. **It is not a state machine.** `state` is assigned at `loop.py:180, 292, 303` and never read to drive a transition. It is a `while` loop with an `if/else` and ledger labels. Fix: add a transition table with illegal-transition assertions, or call it "explicitly labelled control flow".

4. **`HALTED` has two meanings.** `loop.py:280` logs `HALTED` mid-run and continues to `FINALIZE`; `loop.py:435-443` uses it as a terminal state. The §2 table says terminal only. Fix: rename the mid-run event to `CYCLE_HALT` or similar.

5. **"Hard `max_steps` cap" excludes repair turns.** Repair calls (`loop.py:359-420`) do not increment `steps_used`, so the true ceiling is 12 LLM calls. Document it or count them.

6. **"Every state transition appends a TraceEvent" is false.** A repair-turn LLM error (`loop.py:389-393`) records nothing, and failed repair responses are never ledgered. The ledger is also in-memory until the run returns, so a crash loses it.

7. **Uncaught provider failures.** `llm_client.py:115` (`resp.json()`) and `:136` (`data["choices"][0]`) raise `JSONDecodeError`/`KeyError` on a malformed 200. The loop only catches `LLMProviderError`, so the run crashes with no `AgentRunResult`. `finish_reason == "length"` is also unhandled.

8. **`Retry-After` is not honoured as documented.** `llm_client.py:124` caps it at 8 s and ignores the HTTP-date form.

9. **Tool retry has no jitter, cap or timeout.** `_call_mcp_with_retry` sleeps exactly 0.15 s then 0.30 s. The README table maps it to "`base * 2^attempt + jitter`", which is only true for the LLM client. `bridge.py:128` has no timeout, yet §5 claims "503/timeout" handling; a hung stdio server hangs the run.

10. **Blanket `except Exception` marks everything retryable** (`bridge.py:129-141`). That includes a dead subprocess and protocol errors, with no reconnect.

11. **Retry exhaustion collides with the cycle detector.** `check_and_record` runs before dispatch (`loop.py:233`) and counts calls that failed. If a tool exhausts its retries on `TRANSIENT_503` and the model correctly re-issues the call, it gets `CYCLE_DETECTED_WARNING`. Fix: count only calls that returned `ok`, or key on (fingerprint, result hash).

12. **Cycle detection is global exact-match, not cycle detection.**
    - A→B→A→B is caught only because each call is an exact repeat.
    - Any varying argument (`limit` 10→11) evades it; only `max_steps` bounds that.
    - A legitimate re-read after a mutation is blocked, and real async polling is impossible.
    - `_history` (`guards.py:32, 43`) is written and never read.

13. **Halt mid-batch still dispatches the rest of the batch.** `loop.py:289` uses `continue`, so later calls run, including mutating ones, after the model was told tools are disabled.

14. **Mutating-tool idempotency is accidental and undocumented.** `store.py:441-446` uses a deterministic `RPT-{task}-{order}` id with `INSERT OR REPLACE`, so retries are safe here. But the loop retries every tool blindly, with no read-only/idempotent distinction. It is also last-write-wins: a changed verdict silently overwrites the earlier report.

15. **Write-before-validate.** `submit_structured_report` commits before `FinalReport` validation. Repair turns have no tools, so a repaired verdict can diverge from the persisted one. Nothing checks this; `evaluate_run` (`tasks.py:312-346`) never reads the `reports` table.

16. **`arg_repairs` is misnamed and can double-count.** It increments for unknown tools (`:183`), coercions (`:204`) and rejections (`:213`); a coerced-then-rejected call counts twice.

17. **Unbounded context growth.** Full tool payloads are appended (`loop.py:322`) and the full schema is echoed on every arg error (`:220`). There is no token or wall-clock budget.

18. **The stdio transport cannot reproduce the benchmark.** `run_benchmark.py:158` uses in-memory streams. `server.py:220-223` builds no fault rules, so `F01`–`F05` cannot run across a process boundary.

19. **No honest limitations section.** The README table reduces LangGraph to "a `while` loop". Missing versus LangGraph/Temporal:
    - checkpoint and resume
    - human approval before mutating tools
    - durable, exactly-once execution
    - streaming
    - parallel tool execution and multi-agent fanout
    - cancellation and deadlines
    - context compaction

## Critical Benchmark Honesty & Methodological Caveats

All figures below come from `results.json` and `live_traces.jsonl`.

1. **Prompt confound, undisclosed.** `SYSTEM_PROMPT` (`loop.py:31-52`) has six rules and a worked schema example. `BASELINE_SYSTEM_PROMPT` (`baseline.py:27`) is one sentence. The README says both ran "the exact same tasks" and never mentions the prompts differ.

2. **Attribution of the 7 baseline failures:**

| Task | What happened | Guard fired in scratch? |
|---|---|---|
| `F01`, `F02` | Baseline hard-aborts on a retryable error (`baseline.py:166-176`) instead of returning it to the model | Yes, but the baseline is a strawman by construction |
| `F03` | Harness truncates the JSON; baseline hard-aborts (`baseline.py:139-149`) | Yes, synthetic fault |
| `T02` | `root_cause: "None"`, tool-call IDs as `evidence_ids` | No |
| `T09` | `investigate` instead of `escalate` | No |
| `T23` | `total_impact_usd: 0.0` on a reject | No |
| `F05` | `investigate`; scratch prompt rule 3 states the answer | No |

3. **`schema_repairs=0` with `T02`.** Scratch passed `T02` on the first shot; the repair loop did not run. The README's "(no schema repair loop)" implies a causal story the data does not show. The scratch prompt gives example `root_cause` and `evidence_ids` values; the baseline prompt says only "non-empty list of IDs".

4. **The Pydantic validity delta (86.7% vs 100%) is 3 aborts plus `T02`.** `F01`–`F03` count as invalid because the baseline never produced output. No run in either mode needed fence extraction or repair.

5. **`F04` shows the cycle detector was not necessary.** Both loops made the same two `search_records` calls and escalated at step 3. The task prompt itself says "do NOT loop forever". Both reported `total_impact_usd: 0.0` against an expected 12,600 and pass only through `flexible_impact_on_escalate`. `system_design.md` §5 says the baseline "polls until hitting step cutoff without valid output", which the data contradicts.

6. **`F05` attribution is wrong.** The README credits "`POL-MISSING-01` lookup + strict `FinalReport` contract". The baseline also did the lookup and produced a valid report. The difference is prompt rule 3.

7. **n=1 per task on a live router.** No repeats, no confidence intervals. Bolding a 989 ms p50 difference as a win is noise. Baseline latency, tokens and cost include three 1-step aborted runs, so report cost per completed task as well.

8. **Unequal step caps.** Baseline 6 (`run_benchmark.py:177`) versus scratch 10. Harmless here, but disclose it.

9. **Tasks are scripted, not agentic.** Prompts name the tools to call; runs take 2–4 steps. "Multi-step investigation" oversells it.

10. **"100% Real" and "production-grade" overclaim.** Every guard activation came from a synthetic injector, and there were 0 live LLM retries.

**Required fix:** run a 2×2 ablation (baseline loop and scratch loop, each with each prompt) at k≥5 repeats, and report mean ± spread. Add a baseline variant that feeds tool errors back to the model. Until then, add a "Threats to validity" section stating items 1–10.

## Critical UI/UX & CloudFront Static-Readiness Findings

1. **Blank page on S3/CloudFront.** Four absolute `/api/*` fetches plus the `<img src="/api/architecture.svg">`. `loadBenchmark()` has no `res.ok` check or `try/catch`, so a 403/404 fails silently. Absolute paths also break under a subpath.

2. **Server-side dependencies.** Filtering uses query params on `/api/traces`, detail uses `/api/traces/{id}`, and the demo button needs `POST /api/runs`. Fix:
   - Add a build step emitting `dist/data/results.json`, `dist/data/traces.json` (273 KB raw, fine as one file) and `dist/architecture.svg`.
   - Fetch with relative URLs and filter client-side.
   - Hide the demo button when no API is present, or replay a pre-recorded trace.
   - Have FastAPI serve the same `dist/` so there is one code path.

3. **No side-by-side comparison.** Clicking a task row opens only the scratch trace (`jumpToTrace(t.scratch_mcp.run_id)`). The repo's whole thesis is the comparison; it needs a two-column aligned view per task.

4. **First 20 seconds fails.** The first screen is three green "100%" cards with the baseline in 12 px muted text. There is no one-line thesis, n, date or provider, no caveats, and no link to the repo or design doc.

5. **Misleading colour and hardcoded data.** The whole scratch column is green, including tokens and cost where scratch is worse. The baseline guard row is the literal string `0 / 0 / 0 / 0`. The table omits the normal-task and verdict-accuracy rows and a delta column.

6. **No state-machine visualisation.** States appear only as left-border colours, and `VALIDATE` and `REPAIR` share amber. The diagram is a static image on a third tab. Render a per-run state strip with guard events marked.

7. **Trace detail is a JSON wall.** Every event is expanded, with no grouping by step, no collapse and no latency or token bars.

8. **No deep links.** There is no hash routing, so you cannot send `#trace=scratch-F03` to an interviewer.

9. **Dark-only.** No `prefers-color-scheme`, no toggle; the `pre` and `.arch-wrap` backgrounds are hardcoded.

10. **Accessibility and robustness.**
    - Clickable `<tr onclick>` rows are not keyboard-reachable.
    - Tabs have no ARIA roles.
    - Tables clip on mobile (`overflow: hidden`).
    - Inline handlers and script would break under a strict CSP.
    - Latencies render as raw floats (`15179.62ms`).
    - The header says "Real FastMCP / MCPServer".

## Prioritized Action Checklist

**P0: credibility blockers**
- [ ] Add "Threats to validity" to the README: prompt confound, n=1, strawman abort, synthetic faults, `F04` baseline pass, `schema_repairs=0`, unequal caps.
- [ ] Fix false statements: §5 `F04` row, `F05` and `T02` attributions, "~300 lines", "152 lines", `tool_choice="none"`, "every transition", "timeout", jitter on tool retry.
- [ ] Run the 2×2 prompt × loop ablation with k≥5 and publish the variance.
- [ ] Make the UI static: relative `./data/*` URLs, client-side filtering, error states, demo button gated.
- [ ] Drop "production-grade" and "100% Real" from the headers.

**P1: Staff-level substance**
- [ ] Fix the retry-exhaustion and cycle-detector collision; break out of the batch on halt.
- [ ] Add a per-call MCP timeout, jitter and cap; narrow the `except`; classify tools as read-only or mutating and retry only safe ones.
- [ ] Validate before persisting, or grade the `reports` table against the `FinalReport`.
- [ ] Wrap response parsing in `LLMProviderError`; handle `finish_reason="length"`.
- [ ] Either implement a real transition table or rename the claim; give `HALTED` one meaning.
- [ ] Add a "What this does not do" section versus LangGraph and Temporal.
- [ ] Add a side-by-side trace view, deep links and a visible caveats panel in the UI.
- [ ] Add a task where `REPAIR` and cycle halt fire, so each guard has evidence.

**P2: polish**
- [ ] Run the benchmark over stdio with fault rules passed by env or config.
- [ ] Flush the ledger to JSONL incrementally; add token and wall-clock budgets and observation truncation.
- [ ] Light/dark toggle, keyboard-accessible rows, ARIA tabs, mobile table scroll, CSP-safe handlers.
- [ ] Rename `arg_repairs` to `arg_rejections`, fix the double count, and delete the unused `_history`.

---

## Pass 2 — Sign-Off Review

# Pass 2 Sign-Off: `agent-loop-from-scratch`

**How I checked:** I read the `git diff` for `src/` and `tests/`, `bench/results/results.json`, and grepped the UI and traces. I could not execute `pytest`, `ruff` or my trace cross-check script (the session blocked them), so "21/21 passing" is unconfirmed; I only counted 21 test functions statically.

## 1. Docs, rigor and runtime: P0/P1 blockers resolved, with three overclaims left

**No fabricated numbers.**
- `bench/results/` is unmodified since the 12-09 run, and `ui/data/results.json` is byte-identical to it.
- Every README headline figure matches `results.json`: 23/30 vs 30/30, 22/25, 1/5, 26/30, 80% verdict accuracy, tokens 156,122 / 193,056, cost $0.056569 / $0.069859, guards 4/1/0/1.
- The derived figures recompute correctly: $0.002460 and $0.002329 per pass, +23.7% tokens.

**Honesty fixes landed.**
- The caveat sits above the results table.
- The 8-row attribution table credits prompt rules for `T02`/`T09`/`T23`/`F05` and concedes the baseline passed `F04`.
- The docs state that `REPAIR`, hard halt, forced finalize and LLM retries fired 0 times live.
- "State machine" is now "explicitly labelled phase loop", the 12-call ceiling is stated, and there is a "does NOT replace LangGraph/Temporal" section.

**Code fixes confirmed in the diff.**
- `tool_choice="none"` is sent with tools retained (`loop.py:133-140`, asserted in tests).
- The cycle detector is split into `check()`/`record()`, recording only non-transient outcomes.
- A mid-batch halt now `break`s and emits paired `CYCLE_HALTED_SKIPPED` observations.
- Mutating tools are excluded from retry; tool backoff has a cap and ±15% jitter.
- MCP calls have a 30s `wait_for` timeout, and the blanket `except` is narrowed.
- Malformed 200s raise `LLMProviderError`; HTTP-date `Retry-After` is parsed.
- Repair turns are ledgered, the coercion double-count is fixed, and `_history` is deleted.

**Still open or overclaimed.**
1. **The 2×2 ablation was not run.** The headline is still a confounded n=1 delta. It is now disclosed, but not resolved.
2. **"Unit-tested" is claimed for untested paths.** `system_design.md` §5 marks the hung-tool timeout as unit-tested, and README item 6 says the suite verifies the timeout and repair ledgering. No test references `MCP_TOOL_TIMEOUT`, HTTP-date `Retry-After`, `schema_repair_failed`, `repair_llm_error` or `MCP_PROTOCOL_ERROR`. Only 4 of the 7 hardening fixes have tests.
3. **The README links `fable52_review.md` as a "sign-off log".** The file contains only Pass 1 and its header describes only Pass 1; rename the link or append this pass.
4. **New hole from the decoupling.** A tool that returns a retryable error every time is never fingerprinted, so the model can re-issue it each step: up to 10 steps × 3 attempts. Add a per-fingerprint exhaustion cap.
5. **Timed-out mutating call.** It returns `retryable: true` to the model with commit state unknown. This is safe here only because of the upsert key.
6. **Pass 1 items not done.**
   - `finish_reason="length"` is still unhandled.
   - Write-before-validate is documented but not fixed, and the grader still ignores the `reports` table.
   - No task makes `REPAIR` or hard halt fire live.
7. **Small doc drift.** §2 says jitter is added alongside `Retry-After`; `_retry_delay` adds it only on the backoff path. `test_scratch_loop_respects_hard_max_steps` still accepts any of three terminal states.

## 2. UI: meets the static bar, with honesty and accessibility nits

**Confirmed by reading the code.**
- Data loads from relative `./data/*.json` and `./architecture.svg`; `ui/architecture.svg` is identical to the doc copy.
- The `/health` probe is gated to localhost, so there are no API calls on CloudFront.
- Load failures show an error banner; all dynamic content is escaped.
- `#task=F03` and `#tab=…` deep links work on load and on `hashchange`.
- The side-by-side stepper has state strips, a step scrubber and per-task attribution notes.
- The summary table uses honest colouring (tokens and cost amber, latency marked as noise).
- The theme toggle respects `prefers-color-scheme`; tabs have ARIA roles and table rows are keyboard-reachable.

**Gaps.**
1. **Simulator frames are hand-written, not read from `traces.json`.** The panel says "Grounded in real recorded transcripts", but the F04 lure text ("Index syncing; retry…") appears in no recorded trace. The cycle-guard payload also merges the tool observation with ledger fields. Either drive frames from the traces or label the payloads "illustrative". I could not check the frame latencies and token counts.
2. **The local demo is a mismatched comparison.** `UI-DEMO` runs `ORD-1006` but is paired with `F01`'s baseline (`ORD-1002`). Show "no baseline" instead.
3. **Option B logs one 404.** `python3 -m http.server` on localhost passes the hostname gate and probes `/health`. CloudFront is unaffected.
4. **Accessibility.**
   - There is no `prefers-reduced-motion` rule, despite an autoplaying infinite animation.
   - Tabs have no arrow-key navigation.
   - Simulator telemetry has no `aria-live`.
   - `role="button"` on `<tr>` breaks row semantics.
5. **Polish.** The `.muted` class at `index.html:1179` is undefined. KPI cards show "0.0%" if data fails to load. The theme is not persisted. Two simulator scenarios move the packet along an edge that does not start at the previous node.

## 3. Scores and verdict

| | Pass 1 | Pass 2 |
|---|---:|---:|
| Docs + Rigor | 4.5 | **7.5** |
| UI | 4.0 | **7.5** |

**Final hiring signal: Hire at Senior; Lean Hire / not yet at Staff.** The candidate took a hard review, fixed the control-flow bugs correctly, and wrote an attribution table that argues against their own headline. The Staff gap is evidence: the central claim is still a confounded n=1, and three "verified by tests" statements are not true.

**Follow-ups, in order:**
1. Run the 2×2 ablation (loop × prompt, plus an error-passthrough baseline, k≥5) when HF budget permits, and report mean ± spread.
2. Add tests for the timeout, HTTP-date `Retry-After`, repair ledger events and `MCP_PROTOCOL_ERROR`, or soften the three claims.
3. Drive the simulator from `traces.json`.
4. Add a transient-exhaustion cap and `finish_reason="length"` handling.
5. Add one task each where `REPAIR` and hard halt fire live.
6. Add `prefers-reduced-motion`, fix the demo pairing, and append Pass 2 to the review log.


---

### Post-Pass-2 Final Polish Applied Before Push
- Added unit/integration tests covering `MCP_TOOL_TIMEOUT`, `MCP_PROTOCOL_ERROR`, `schema_repair_failed`, `repair_llm_error`, and HTTP-date `Retry-After` (capped at `8.0s`) — bringing the offline suite to **24/24 passing** (`HF_TOKEN="" uv run pytest -v`).
- Fixed `doc/system_design.md` §2 `Retry-After` wording so jitter is documented only on the exponential backoff fallback path.
- Added `@media (prefers-reduced-motion: reduce)` + reduced-motion auto-play pause, `aria-live="polite"` on simulator telemetry, arrow-key navigation on ARIA tabs, `.muted` CSS class, valid `<tr>` semantics, clarified simulator walkthrough caption, and fixed `UI-DEMO` baseline pairing (`baseline: null`).
