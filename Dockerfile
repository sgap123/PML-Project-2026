FROM python:3.11-slim

# uv: fast Python package manager (pinned for reproducible builds)
COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /uvx /bin/

# VS Code's Git extension always runs git with LC_ALL=en_US.UTF-8; the slim image
# lacks that locale, so Git hooks print "setlocale" warnings that VS Code shows as errors
RUN apt-get update \
    && apt-get install -y --no-install-recommends locales \
    && sed -i 's/^# *en_US.UTF-8 UTF-8/en_US.UTF-8 UTF-8/' /etc/locale.gen \
    && locale-gen \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    LANG=en_US.UTF-8 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PATH=/opt/venv/bin:$PATH

WORKDIR /workspace

# Install dependencies first, so this layer is cached until the lock changes
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked

COPY . .

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
