# Two images from one file; `src` comes last, so a code change downloads nothing again. Both use /app, so a path in a Playwright report means the same file
# on the worker and in the runner.
#   docker build --target server -t agentic-qa-server:local .
#   docker build --target runner -t agentic-qa-runner:local .
FROM python:3.13-slim-trixie AS base
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 PATH=/app/.venv/bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# only what decides the packages: any other file here would download them all again
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra server --no-install-project
RUN groupadd -g 10001 app && useradd -u 10001 -g app -d /home/app -m app \
 && mkdir -p sandbox/transfer sandbox/work && chown -R app:app sandbox
# the engine finds its project folder from its own file: keep it importable from /app/src
ENV PYTHONPATH=/app/src

FROM base AS server
# pinned here, never downloaded when a run starts
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_TOOL_DIR=/opt/tools UV_TOOL_BIN_DIR=/usr/local/bin uv tool install mcp-atlassian==0.24.11 --with httpx2==2.18.1
# the demo app's settings (worker/config.py) and its map for the explorer
COPY target_app/target.json target_app/app_map.md ./target_app/
# for the download of a run's tests (worker/bundle.py)
COPY package.json ./
COPY e2e ./e2e
COPY src ./src
USER 10001:10001
# /tmp: Fargate has no tmpfs; a volume is writable although the system is read-only
VOLUME /app/sandbox /tmp

FROM base AS runner
# Runs generated and customer code. Node, Chromium, the engine and the demo shop; no secret.
COPY --from=node:26-trixie-slim /usr/local/bin/node /usr/local/bin/node
COPY --from=node:26-trixie-slim /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 \
 && rm -rf /var/lib/apt/lists/* \
 && ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx
COPY package.json package-lock.json ./
RUN npm ci --ignore-scripts --no-audit --no-fund && npm cache clean --force
RUN PLAYWRIGHT_BROWSERS_PATH=/ms-playwright npx playwright install --with-deps chromium \
 && rm -rf /var/lib/apt/lists/*
COPY target_app ./target_app
RUN --mount=type=cache,target=/root/.cache/uv uv sync --project target_app --locked --no-dev
# The engine starts the demo shop with `uv run`; here that means the installed copy, offline.
COPY runner/uv-run /usr/local/bin/uv
COPY playwright.config.ts tsconfig.json eslint.config.mjs ./
COPY e2e ./e2e
COPY src ./src
ENV HOME=/app/sandbox/.home
USER 10001:10001
VOLUME /app/sandbox /tmp
CMD ["python", "-m", "agentic_qa_server.isolation.job"]
