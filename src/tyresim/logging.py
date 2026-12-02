"""
Structured logging for the tyresim pipeline.

Uses structlog for machine-readable JSON output in production and
colour-coded pretty output during local development.

Why structlog?
  It logs key-value events ("cleaning_round", round=3, removed_pct=0.21) that
  render as readable text locally and as one JSON object per line in CI or
  when piped, so logs can be searched and parsed without regexes.

Every CLI run emits a "run_started" event with the config hash, random seed
and git SHA, so any output is traceable to the exact code and parameters.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import structlog

from tyresim.config import LOG_JSON_ENV_VAR, bootstrap_env


def git_sha() -> str:
    """The code's git commit SHA (first 8 chars), or 'unknown' if not in a git checkout.

    Asks the repository this package lives in, not the current directory, so
    a run started from anywhere records the version of the code that ran.
    Appends "-dirty" when the package's tracked source has uncommitted edits:
    then the SHA alone doesn't identify the code that produced an output.
    """
    here = Path(__file__).resolve().parent
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short=8", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            cwd=here,
        )
        sha = result.stdout.strip()
        if not sha:
            return "unknown"
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", "."],
            capture_output=True,
            text=True,
            check=False,
            cwd=here,
        )
        return f"{sha}-dirty" if status.stdout.strip() else sha
    except FileNotFoundError:
        return "unknown"


class _StderrWriter:
    """Writes to whatever sys.stderr is *now*.

    Binding sys.stderr once at configure time breaks when it is later swapped
    (test runners, CliRunner) and the original stream is closed.
    """

    def write(self, text: str) -> int:
        return sys.stderr.write(text)

    def flush(self) -> None:
        sys.stderr.flush()


def configure_logging(*, dev: bool | None = None) -> None:
    """Configure structlog once at process startup.

    Args:
        dev: Force pretty (True) or JSON (False) output. By default output is
             pretty when stdout is a TTY, unless TYRESIM_LOG_JSON (env or
             .env) is 1/true/yes.
    """
    if dev is None:
        dev = sys.stdout.isatty() and (bootstrap_env(LOG_JSON_ENV_VAR) or "").lower() not in (
            "1",
            "true",
            "yes",
        )

    shared_processors: list[structlog.types.Processor] = [
        # processors.add_log_level works with any logger; the stdlib variants
        # (and stdlib.add_logger_name) require stdlib loggers and crash with
        # the PrintLogger used here.
        structlog.processors.add_log_level,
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
        # Logs go to stderr so command output on stdout stays clean to pipe.
        logger_factory=structlog.PrintLoggerFactory(file=_StderrWriter()),  # type: ignore[arg-type]
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.BoundLogger:
    """Return a logger whose events carry logger=<name>."""
    return structlog.get_logger().bind(logger=name)  # type: ignore[no-any-return]


def log_run_start(logger: structlog.BoundLogger, config_hash: str, seed: int) -> None:
    """Emit the standard 'run started' event at the top of every CLI command.

    Records config_hash, random_seed and git_sha so any output file can be
    traced back to the exact parameter set and code version that produced it.
    """
    logger.info(
        "run_started",
        config_hash=config_hash,
        random_seed=seed,
        git_sha=git_sha(),
    )
