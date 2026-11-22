# Stage 1: build the virtual environment
FROM python:3.12-slim AS builder

WORKDIR /build

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Copy dependency specs first for layer caching
COPY pyproject.toml .
COPY uv.lock* .

# Install production deps only; skip dev group
RUN uv sync --frozen --no-dev --no-install-project

# Copy source and install the project itself
COPY src/ src/
RUN uv sync --frozen --no-dev


# Stage 2: minimal runtime image
FROM python:3.12-slim AS runtime

# Non-root user for security
RUN groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid appuser --shell /bin/bash --create-home appuser

WORKDIR /app

# Copy uv and the built environment from the builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/
COPY --from=builder /build/.venv .venv
COPY --from=builder /build/src src

# App needs configs and optionally pre-computed artifacts
COPY configs/ configs/
# Artifacts are bind-mounted in dev; baked in for Streamlit deploy
# COPY artifacts/ artifacts/

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app/src:$PYTHONPATH"
# Never buffer stdout/stderr so logs appear in Docker without delay
ENV PYTHONUNBUFFERED=1

USER appuser

# Default entrypoint: CLI. Override with `streamlit run app/Home.py` for the app.
ENTRYPOINT ["python", "-m", "tyresim.cli"]
CMD ["--help"]
