#!/usr/bin/env bash
# PreToolUse hook: block Claude from editing or creating secret files
# (.env, credentials, tokens). Exit 2 blocks the edit and tells Claude why.
# Needs: jq.

FILE=$(jq -r '.tool_input.file_path // empty')
NAME=$(basename "$FILE")

case "$NAME" in
  .env|.env.*|*credentials*|*secret*|*token*)
    if [[ "$NAME" == ".env.example" ]]; then exit 0; fi
    echo "Blocked: $NAME may contain secrets (e.g. F1TV credentials). Edit it by hand, never through Claude." >&2
    exit 2
    ;;
esac
exit 0
