"""Real MCP client bridge translating MCP tool discovery & invocation for the scratch agent loop."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

from mcp import Client, ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer


@dataclass
class ToolDescriptor:
    """Normalized tool metadata discovered from an MCP server."""

    name: str
    description: str
    input_schema: dict[str, Any]

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description or f"MCP tool {self.name}",
                "parameters": self.input_schema,
            },
        }


@dataclass
class MCPToolResult:
    """Normalized outcome of calling a tool across the MCP boundary."""

    tool_name: str
    arguments: dict[str, Any]
    ok: bool
    is_retryable: bool
    error_code: str | None
    content_text: str
    parsed_json: dict[str, Any] | None
    latency_ms: float


class MCPToolBridge:
    """Async context manager bridging either an in-memory MCPServer or a stdio MCP subprocess."""

    def __init__(
        self,
        *,
        server: MCPServer | None = None,
        stdio_params: StdioServerParameters | None = None,
        tool_timeout_s: float = 30.0,
    ) -> None:
        if (server is None) == (stdio_params is None):
            raise ValueError("Provide exactly one of `server` or `stdio_params`.")
        self._server = server
        self._stdio_params = stdio_params
        self.tool_timeout_s = tool_timeout_s
        self._stack: AsyncExitStack | None = None
        self._session: Client | ClientSession | None = None
        self.tools: dict[str, ToolDescriptor] = {}

    @classmethod
    def for_stdio_subprocess(
        cls,
        db_path: str = ":memory:",
        python_executable: str | None = None,
    ) -> MCPToolBridge:
        """Create a bridge that launches `python -m agent_loop.mcp_server` over real MCP stdio."""
        params = StdioServerParameters(
            command=python_executable or sys.executable,
            args=["-m", "agent_loop.mcp_server"],
            env={"AGENT_LOOP_DB": db_path},
        )
        return cls(stdio_params=params)

    async def __aenter__(self) -> MCPToolBridge:
        self._stack = AsyncExitStack()
        if self._server is not None:
            self._session = await self._stack.enter_async_context(Client(self._server))
        else:
            assert self._stdio_params is not None
            read_stream, write_stream = await self._stack.enter_async_context(
                stdio_client(self._stdio_params)
            )
            session = await self._stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await session.initialize()
            self._session = session

        await self.refresh_tools()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
            self._session = None

    async def refresh_tools(self) -> list[ToolDescriptor]:
        assert self._session is not None, "MCPToolBridge must be entered as an async context manager."
        result = await self._session.list_tools()
        self.tools = {}
        for tool in result.tools:
            schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {
                "type": "object",
                "properties": {},
            }
            self.tools[tool.name] = ToolDescriptor(
                name=tool.name,
                description=tool.description or "",
                input_schema=dict(schema),
            )
        return list(self.tools.values())

    def openai_tools(self) -> list[dict[str, Any]]:
        return [desc.to_openai_tool() for desc in self.tools.values()]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> MCPToolResult:
        assert self._session is not None, "MCPToolBridge must be entered as an async context manager."
        t0 = time.perf_counter()
        try:
            res = await asyncio.wait_for(
                self._session.call_tool(name, arguments),
                timeout=self.tool_timeout_s,
            )
        except TimeoutError:
            elapsed = (time.perf_counter() - t0) * 1000.0
            msg = f"MCP_TOOL_TIMEOUT: '{name}' exceeded {self.tool_timeout_s}s timeout."
            return MCPToolResult(
                tool_name=name,
                arguments=arguments,
                ok=False,
                is_retryable=True,
                error_code="MCP_TOOL_TIMEOUT",
                content_text=json.dumps({"error": True, "retryable": True, "error_code": "MCP_TOOL_TIMEOUT", "message": msg}),
                parsed_json={"error": True, "retryable": True, "error_code": "MCP_TOOL_TIMEOUT", "message": msg},
                latency_ms=round(elapsed, 2),
            )
        except (ConnectionError, BrokenPipeError, OSError) as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            msg = f"MCP_TRANSPORT_ERROR: {exc}"
            return MCPToolResult(
                tool_name=name,
                arguments=arguments,
                ok=False,
                is_retryable=True,
                error_code="MCP_TRANSPORT_ERROR",
                content_text=json.dumps({"error": True, "retryable": True, "error_code": "MCP_TRANSPORT_ERROR", "message": msg}),
                parsed_json={"error": True, "retryable": True, "error_code": "MCP_TRANSPORT_ERROR", "message": msg},
                latency_ms=round(elapsed, 2),
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            msg = f"MCP_PROTOCOL_ERROR: {exc}"
            return MCPToolResult(
                tool_name=name,
                arguments=arguments,
                ok=False,
                is_retryable=False,
                error_code="MCP_PROTOCOL_ERROR",
                content_text=json.dumps({"error": True, "retryable": False, "error_code": "MCP_PROTOCOL_ERROR", "message": msg}),
                parsed_json={"error": True, "retryable": False, "error_code": "MCP_PROTOCOL_ERROR", "message": msg},
                latency_ms=round(elapsed, 2),
            )

        elapsed = (time.perf_counter() - t0) * 1000.0
        is_mcp_error = bool(getattr(res, "is_error", getattr(res, "isError", False)))
        parts: list[str] = []
        for item in res.content:
            text = getattr(item, "text", None)
            parts.append(text if text is not None else str(item))
        raw_text = "\n".join(parts)

        parsed: dict[str, Any] | None = None
        try:
            candidate = json.loads(raw_text)
            if isinstance(candidate, dict):
                parsed = candidate
        except json.JSONDecodeError:
            parsed = None

        payload_err = bool(parsed and parsed.get("error") is True)
        is_retryable = bool(parsed and parsed.get("retryable") is True)
        error_code = parsed.get("error_code") if parsed else ("MCP_TOOL_ERROR" if is_mcp_error else None)
        ok = (not is_mcp_error) and (not payload_err)

        return MCPToolResult(
            tool_name=name,
            arguments=arguments,
            ok=ok,
            is_retryable=is_retryable,
            error_code=error_code,
            content_text=raw_text,
            parsed_json=parsed,
            latency_ms=round(elapsed, 2),
        )
