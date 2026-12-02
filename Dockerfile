# syntax=docker/dockerfile:1
# Multi-stage build for mnemo: the image serves the HTTP MCP endpoint
# (`python -m mnemo`); stdio is `n24q02m-mnemo mcp` on a host install.
# Python 3.13 + sqlite-vec.
# Build:  docker build -t <repo>:http .
# Bind host/port and auth come from ~/.n24q02m/mnemo/config.toml ([server];
# port defaults to 8000), overridable via MNEMO_HOST / MNEMO_PORT.

# ========================
# Stage 1: Builder
# ========================
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim@sha256:531f855bda2c73cd6ef67d56b733b357cea384185b3022bd09f05e002cd144ca AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=1

WORKDIR /app

# Install dependencies first (cached when deps don't change).
# --frozen: install from the committed uv.lock exactly as-is, skipping
# re-resolution — this is what pins n24q02m-hull and every other dependency
# to the audited revisions.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

# Copy application code and install the project
COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# ========================
# Stage 2: Runtime (HTTP MCP endpoint; single target)
# ========================
FROM python:3.13-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3 AS http

LABEL org.opencontainers.image.source="https://github.com/n24q02m/mnemo"
LABEL io.modelcontextprotocol.server.name="io.github.n24q02m/mnemo"

WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY --from=builder /app/skills /app/skills

# Set environment variables.
# Persistence contract: every data path in the server (mnemo_config_dir,
# db_path_for_namespace, hull instance settings) resolves under
# ~/.n24q02m/mnemo via HOME (or N24Q02M_HOME), so HOME must point at
# the volume for memories.db, subs/ and config.toml to persist in
# /data instead of vanishing with the container layer.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    HOME=/data

# Create non-root user and set permissions; pre-create the on-volume
# instance dir so the app never writes into a volume root it does not own.
RUN groupadd -r appuser && useradd -r -g appuser -d /home/appuser -m appuser \
    && mkdir -p /data/.n24q02m/mnemo \
    && chown -R appuser:appuser /app /data /home/appuser

VOLUME /data
USER appuser

# Default [server] port from ~/.n24q02m/mnemo/config.toml (hull settings default
# 8000); override via config or MNEMO_PORT.
EXPOSE 8000
ENTRYPOINT ["python", "-m", "mnemo"]
