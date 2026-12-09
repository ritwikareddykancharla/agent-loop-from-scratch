FROM python:3.13-slim

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY bench ./bench
COPY doc ./doc
COPY ui ./ui

RUN uv sync --no-dev --frozen || uv sync --no-dev

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "agent_loop.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
