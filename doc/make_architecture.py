"""Generate doc/architecture.excalidraw cleanly on a grid with zero overlapping labels or crossed arrows."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "/Users/ritwika/projects/interview-prep/portfolio/scripts/excalidraw-render")
from excal import (  # noqa: E402
    BG_BLUE,
    BG_GRAY,
    BG_GREEN,
    BG_ORANGE,
    BG_RED,
    BG_VIOLET,
    BG_YELLOW,
    GRAY,
    RED,
    STROKE_BLUE,
    STROKE_GREEN,
    STROKE_VIOLET,
    STROKE_YELLOW,
    Diagram,
)


def build() -> Diagram:
    d = Diagram()
    d.title(
        "agent-loop-from-scratch — Explicit State Machine + Real MCP",
        "Zero LangChain · Bounded retries, cycle detection, Pydantic v2 repair, JSON-RPC 2.0 MCP",
        x=40,
        y=18,
    )

    # Outer groups (all shifted down to y=138 so the top LLM bus at y=110 sits cleanly above every group)
    d.group(40, 138, 225, 480, "Entrypoints & Ledger", color=GRAY)
    d.group(320, 138, 660, 480, "Scratch Agent Loop (Pure Python, max_steps=10)", color=STROKE_BLUE)
    d.group(1045, 138, 275, 200, "LLM Provider (Raw httpx)", color=STROKE_VIOLET)
    d.group(1045, 372, 275, 246, "Real MCP Server (mcp SDK)", color=STROKE_GREEN)

    # Left column: Entrypoints & Ledger
    d.box("bench", 60, 185, 185, 76, "30-Task Benchmark\n& CLI / FastAPI", bg=BG_GRAY, stroke=GRAY, size=15)
    d.box("ledger", 60, 342, 185, 92, "TranscriptLedger\nAppend-only JSONL\nstep + token + cost", bg=BG_YELLOW, stroke=STROKE_YELLOW, size=14)
    d.box("ui", 60, 495, 185, 84, "Trace Inspector UI\nGET /api/traces\nGET /api/results", bg=BG_GRAY, stroke=GRAY, size=14)

    # Center group: Explicit State Machine (generous horizontal gaps)
    d.box("plan", 345, 185, 175, 76, "1. PLAN\nOpenAI tools[]\nstep <= max_steps", bg=BG_BLUE, stroke=STROKE_BLUE, size=14)
    d.box("validate", 565, 185, 180, 76, "2. VALIDATE\nArg JSON schema\nCycleDetector", bg=BG_ORANGE, stroke=STROKE_YELLOW, size=14)
    d.box("tool_call", 790, 185, 165, 76, "3. TOOL_CALL\nMCP call_tool()\nExp backoff x2", bg=BG_GREEN, stroke=STROKE_GREEN, size=14)

    d.box("finalize", 345, 342, 175, 78, "6. FINALIZE\nVerified FinalReport\n(or HALTED/FAILED)", bg=BG_GREEN, stroke=STROKE_GREEN, size=14)
    d.box("repair", 575, 342, 170, 78, "5. REPAIR (1-2x)\nPydantic v2 check\nFeed ValidationError", bg=BG_RED, stroke=RED, size=14)
    d.box("observe", 790, 342, 165, 78, "4. OBSERVE\nrole='tool' msg\nLatency + error", bg=BG_BLUE, stroke=STROKE_BLUE, size=14)

    # Guard summary box inside center group (concise lines with generous margins)
    d.box(
        "guards",
        345,
        472,
        610,
        120,
        "Deterministic Guardrails (Zero Framework Magic)\n"
        "• CycleDetector: SHA-256(tool, sorted_args) -> warn 2nd, halt 3rd\n"
        "• Arg Validator: coerces string ints, rejects broken JSON safely\n"
        "• Bounded Retries: HTTP 429/5xx + MCP TRANSIENT_503 exp backoff",
        bg="#f8f9fa",
        stroke=GRAY,
        size=13,
    )

    # Right top: HF Router
    d.box("hf", 1068, 185, 228, 128, "HF Inference Router\n/v1/chat/completions\nQwen2.5-72B-Instruct\n429/5xx Backoff + Cost", bg=BG_VIOLET, stroke=STROKE_VIOLET, size=14)

    # Right bottom: Real MCP Server + SQLite
    d.box("mcp", 1068, 412, 228, 80, "MCPServer (JSON-RPC 2.0)\n6 typed ops tools +\noptional FaultInjector", bg=BG_GREEN, stroke=STROKE_GREEN, size=14)
    d.box("sqlite", 1068, 522, 228, 72, "SQLite Ops Store\norders · inventory · policies\nincidents · reports", bg=BG_YELLOW, stroke=STROKE_YELLOW, size=13)

    # Arrows: Left -> Loop
    d.arrow([(245, 223), (345, 223)], start="bench", end="plan", label="prompt", label_at=(268, 200))

    # Arrows: Top state-machine row
    d.arrow([(520, 223), (565, 223)], start="plan", end="validate")
    d.arrow([(745, 223), (790, 223)], start="validate", end="tool_call")

    # PLAN <-> HF Router (routed cleanly ABOVE all group borders at y=112)
    d.arrow(
        [(432, 185), (432, 112), (1182, 112), (1182, 185)],
        start="plan",
        end="hf",
        both=True,
        color=STROKE_VIOLET,
        label="HTTPS chat/completions + OpenAI tools[]",
        label_at=(680, 88),
    )

    # TOOL_CALL -> OBSERVE
    d.arrow([(872, 261), (872, 342)], start="tool_call", end="observe")

    # TOOL_CALL <-> MCPServer (routed cleanly in the 65px channel between center and right groups)
    d.arrow(
        [(955, 223), (1012, 223), (1012, 452), (1068, 452)],
        start="tool_call",
        end="mcp",
        both=True,
        color=STROKE_GREEN,
        label="MCP",
        label_at=(988, 330),
    )

    # MCP -> SQLite
    d.arrow([(1182, 492), (1182, 522)], start="mcp", end="sqlite", color=STROKE_GREEN)

    # OBSERVE -> PLAN (next loop iteration, routed cleanly in the 81px channel between rows at y=296)
    d.arrow(
        [(790, 365), (768, 365), (768, 296), (485, 296), (485, 261)],
        start="observe",
        end="plan",
        color=STROKE_BLUE,
        label="next step (role='tool')",
        label_at=(572, 274),
    )

    # PLAN -> FINALIZE (when no tool_calls)
    d.arrow([(412, 261), (412, 342)], start="plan", end="finalize", label="final text", label_at=(342, 292))

    # FINALIZE <-> REPAIR (red dashed recovery path on Pydantic ValidationError)
    d.arrow(
        [(520, 381), (575, 381)],
        start="finalize",
        end="repair",
        both=True,
        color=RED,
        dashed=True,
        label="repair",
        label_at=(528, 356),
    )

    # Loop -> Ledger -> UI
    d.arrow(
        [(345, 381), (245, 381)],
        start="finalize",
        end="ledger",
        color=STROKE_YELLOW,
        label="events",
        label_at=(272, 358),
    )
    d.arrow([(152, 434), (152, 495)], start="ledger", end="ui", color=GRAY)

    return d


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "architecture.excalidraw"
    build().save(str(out))
    print(f"Wrote {out}")
