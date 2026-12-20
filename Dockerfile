# syntax=docker/dockerfile:1

ARG PYTHON_VERSION=3.14.11
FROM python:${PYTHON_VERSION}-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv

COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /uvx /bin/

WORKDIR /app

# Extras to install, e.g. "--extra rerank --extra graph".
ARG KB_EXTRAS=""

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-dev ${KB_EXTRAS}

COPY . .

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev ${KB_EXTRAS}

ARG UID=10001
RUN adduser --disabled-password --gecos "" --home "/home/appuser" --shell "/sbin/nologin" \
    --uid "${UID}" appuser \
    && mkdir -p /app/data && chown -R appuser /app/data

USER appuser
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000

CMD ["knowledge-base-mcp-server"]
