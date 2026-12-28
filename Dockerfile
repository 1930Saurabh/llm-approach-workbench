FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONPATH=/app/src

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev

COPY config ./config
COPY data/benchmark ./data/benchmark
COPY docs ./docs
COPY src ./src

EXPOSE 8001 8501

CMD ["uv", "run", "python", "-m", "uvicorn", "workbench.api:app", "--host", "0.0.0.0", "--port", "8001"]
