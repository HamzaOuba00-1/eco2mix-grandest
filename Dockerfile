# Two stages: uv and its download cache stay in the build stage; the final image holds only
# Python and the virtual environment (WattCast installed as a regular, non-editable package).

FROM python:3.12-slim AS build

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv

WORKDIR /app

# Optional dependencies. Local stack (docker compose): everything, Prefect included.
# Cloud Run image: --build-arg EXTRAS="--extra gcp" (no Prefect, a much smaller image).
ARG EXTRAS="--all-extras"

# Dependencies first: this layer is rebuilt only when pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev $EXTRAS --no-install-project

COPY src/ ./src/
RUN uv sync --frozen --no-dev $EXTRAS --no-editable


FROM python:3.12-slim

# Links the image published on GitHub Container Registry to its repository.
LABEL org.opencontainers.image.source="https://github.com/HamzaOuba00-1/eco2mix-grandest" \
      org.opencontainers.image.description="WattCast: day-ahead electricity consumption forecast for Grand Est"

# No .pyc files written at run time, unbuffered logs (visible in real time in the logs).
# The package lives in site-packages, so data and artifact folders are set explicitly.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    WATTCAST_DATA_DIR=/app/data \
    WATTCAST_ARTIFACTS_URI=/app/artifacts

COPY --from=build /opt/venv /opt/venv

# Non-root user. Mounted folders must exist and belong to it: Docker creates missing
# mount points as root, which would make the volumes unwritable.
RUN useradd --create-home appuser \
    && mkdir -p /app/data /app/artifacts /app/.prefect \
    && chown -R appuser:appuser /app
USER appuser
WORKDIR /app

# Cloud Run sets PORT; 8000 elsewhere. The scheduled job overrides the command (wattcast cycle).
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn wattcast.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
