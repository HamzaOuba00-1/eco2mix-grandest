FROM python:3.12-slim

# No .pyc files, unbuffered logs (visible in real time in `docker logs`).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv

WORKDIR /app

# Dependencies first: this layer is rebuilt only when pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --all-extras --no-install-project

COPY src/ ./src/
RUN uv sync --frozen --no-dev --all-extras

# Non-root user. Mounted folders must exist and belong to it: Docker creates missing
# mount points as root, which would make the volumes unwritable.
RUN useradd --create-home appuser \
    && mkdir -p /app/data /app/artifacts /app/.prefect \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "wattcast.api:app", "--host", "0.0.0.0", "--port", "8000"]
