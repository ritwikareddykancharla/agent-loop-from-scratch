"""Entrypoint for `python -m agent_loop.mcp_server` over MCP stdio transport."""

from agent_loop.mcp_server.server import main

if __name__ == "__main__":
    main()
