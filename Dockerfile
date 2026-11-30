# Stage 1: build the virtual environment
FROM python:3.12-slim AS builder

# Same path as the runtime stage: the venv's scripts (streamlit, tyresim)
# have this interpreter path in their shebang.
WORKDIR /app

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
COPY --from=builder /app/.venv .venv
COPY --from=builder /app/src src

# The app runs only on what the pipeline committed: config, fitted artifacts,
# season reports, model-ready laps (for the degradation plots) and the docs.
COPY configs/ configs/
COPY artifacts/ artifacts/
COPY reports/ reports/
COPY data/features/ data/features/
COPY docs/ docs/
COPY app/ app/
COPY .streamlit/ .streamlit/

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH=/app/src
# Never buffer stdout/stderr so logs appear in Docker without delay
ENV PYTHONUNBUFFERED=1

USER appuser

EXPOSE 8501

# Default: the Streamlit app on port 8501. For the CLI (the baked-in reports/ is
# read-only for the non-root user, so write runs elsewhere with --out):
#   docker run --rm --entrypoint tyresim <image> optimise --season 2026 --circuit japan --out /tmp/strategy
ENTRYPOINT ["python", "-m", "streamlit", "run", "app/Home.py", "--server.port=8501", "--server.address=0.0.0.0"]
