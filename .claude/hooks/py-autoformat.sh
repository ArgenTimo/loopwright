#!/usr/bin/env bash
# py-autoformat.sh — PostToolUse (Edit|Write|MultiEdit). Formats and auto-fixes the edited
# Python file with ruff. NEVER blocks: always exits 0.
set -uo pipefail
[ "${LW_RUNTIME:-}" = "1" ] && exit 0

input="$(cat 2>/dev/null || true)"
f=""
if command -v jq >/dev/null 2>&1; then
  f="$(printf '%s' "$input" | jq -r '.tool_input.file_path // .tool_input.path // empty' 2>/dev/null || true)"
else
  f="$(printf '%s' "$input" | sed -n 's/.*"file_path"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n1)"
fi
case "$f" in *.py) ;; *) exit 0 ;; esac
[ -f "$f" ] || exit 0

cd "${CLAUDE_PROJECT_DIR:-$PWD}" 2>/dev/null || exit 0
if [ -f uv.lock ] && command -v uv >/dev/null 2>&1; then RUFF="uv run --quiet ruff"
elif command -v ruff >/dev/null 2>&1; then RUFF="ruff"
else exit 0; fi

$RUFF format --quiet "$f" >/dev/null 2>&1 || true
$RUFF check --fix --quiet --exit-zero "$f" >/dev/null 2>&1 || true
exit 0
