#!/usr/bin/env bash
# secret-scan.sh — PreToolUse (Bash). Acts only on `git commit`. Blocks only when the staged
# diff contains a credential-shaped string. Uses gitleaks if installed, else secret-patterns.txt.
# Matches are redacted before printing.
set -uo pipefail
[ "${LW_RUNTIME:-}" = "1" ] && exit 0

input="$(cat 2>/dev/null || true)"
cmd=""
command -v jq >/dev/null 2>&1 && cmd="$(printf '%s' "$input" | jq -r '.tool_input.command // empty' 2>/dev/null || true)"
[ -z "$cmd" ] && cmd="$(printf '%s' "$input" | sed -n 's/.*"command"[[:space:]]*:[[:space:]]*"\(.*\)".*/\1/p' | head -n1)"
printf '%s' "$cmd" | grep -Eq '(^|[;&|[:space:]])git[[:space:]]+(-C[[:space:]]+[^[:space:]]+[[:space:]]+)?commit' || exit 0

cd "${CLAUDE_PROJECT_DIR:-$PWD}" 2>/dev/null || exit 0
git rev-parse --show-toplevel >/dev/null 2>&1 || exit 0

# `git commit -a` / `-am`: tracked modifications get staged by the commit itself.
if printf '%s' "$cmd" | grep -Eq 'commit[^;&|]*[[:space:]]-[a-zA-Z]*a'; then
  diff_cmd="git diff HEAD -U0"
else
  diff_cmd="git diff --cached -U0"
fi

if command -v gitleaks >/dev/null 2>&1 && [ "$diff_cmd" = "git diff --cached -U0" ]; then
  if ! out="$(gitleaks protect --staged --redact --no-banner 2>&1)"; then
    { echo "secret-scan: BLOCKED — gitleaks found a credential in the staged diff."
      printf '%s\n' "$out" | tail -n 20
      echo "Unstage it and move the value to the environment. If it was real, rotate it."; } >&2
    exit 2
  fi
  exit 0
fi

pats="${CLAUDE_PROJECT_DIR:-$PWD}/.claude/hooks/secret-patterns.txt"
[ -f "$pats" ] || exit 0
added="$(eval "$diff_cmd" 2>/dev/null | grep '^+' | grep -v '^+++' || true)"
[ -z "$added" ] && exit 0

hits=""
while IFS= read -r p; do
  case "$p" in ''|\#*) continue ;; esac
  m="$(printf '%s' "$added" | grep -Eo -- "$p" 2>/dev/null | head -n 2 || true)"
  [ -n "$m" ] && hits="${hits}  - pattern ${p}: $(printf '%s' "$m" | head -n1 | cut -c1-6)…[redacted]
"
done < "$pats"

if [ -n "$hits" ]; then
  { echo "secret-scan: BLOCKED — staged changes contain credential-shaped strings:"
    printf '%s' "$hits"
    echo "If this is a deliberate test fixture, make it obviously fake (e.g. FAKE_) or add an"
    echo "exclusion to .claude/hooks/secret-patterns.txt. If it was real, rotate it."; } >&2
  exit 2
fi
exit 0
