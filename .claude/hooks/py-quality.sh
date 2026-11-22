#!/usr/bin/env bash
# PostToolUse hook: after Claude edits or writes a Python file, auto-format it
# and lint it. If lint problems remain, exit 2 so the messages go back to
# Claude and it fixes them straight away.
# Needs: jq, uv (with ruff as a dev dependency once Phase 0 has added it).

FILE=$(jq -r '.tool_input.file_path // empty')

# Only act on Python files.
[[ "$FILE" == *.py ]] || exit 0

# ruff isn't installed until Phase 0 adds it, so skip quietly before then.
cd "$CLAUDE_PROJECT_DIR" || exit 0
uv run --quiet ruff --version >/dev/null 2>&1 || exit 0

uv run --quiet ruff format "$FILE" >/dev/null 2>&1

if ! OUT=$(uv run --quiet ruff check --fix "$FILE" 2>&1); then
  echo "ruff found problems in $FILE. Fix them before moving on:" >&2
  echo "$OUT" >&2
  exit 2
fi
exit 0
