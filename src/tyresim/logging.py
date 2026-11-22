"""
Structured logging for the tyresim pipeline.

Uses structlog for machine-readable JSON output in production and
colour-coded pretty output during local development.

Why structlog?
  Every CLI run emits a "run started" event that includes the config hash,
  random seed and git SHA. This makes any output file fully traceable to the
  exact code and parameters that produced it — a requirement for reproducibility.
"""

from __future__ import annotations

import os
import subprocess
import sys

import structlog


def _git_sha() -> str:
    """Return the current git commit SHA (first 8 chars), or 'unknown'."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short=8", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip() or "unknown"
    except FileNotFoundError:
        return "unknown"


def configure_logging(*, dev: bool | None = None) -> None:
    """Configure structlog once at process startup.

    Args:
        dev: Force pretty (True) or JSON (False) output.
             Defaults to True when stdout is a TTY, False otherwise.
    """
    if dev is None:
        dev = sys.stdout.isatty() and os.environ.get("TYRESIM_LOG_JSON", "").lower() not in (
            "1",
            "true",
            "yes",
        )

    shared_processors: list[structlog.types.Processor] = [
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    if dev:
        renderer: structlog.types.Processor = structlog.dev.ConsoleRenderer()
    else:
        renderer = structlog.processors.JSONRenderer()

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.BoundLogger,
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.BoundLogger:
    """Return a logger bound to *name*."""
    return structlog.get_logger(name)  # type: ignore[no-any-return]


def log_run_start(logger: structlog.BoundLogger, config_hash: str, seed: int) -> None:
    """Emit the standard 'run started' event at the top of every CLI command.

    Records config_hash, random_seed and git_sha so any output file can be
    traced back to the exact parameter set and code version that produced it.
    """
    logger.info(
        "run_started",
        config_hash=config_hash,
        random_seed=seed,
        git_sha=_git_sha(),
    )
