#!/usr/bin/env bash
# stop-gate.sh — Stop hook. Fast tier only: ruff check + pytest -m "not slow" -x.
#
#   * no-op in runtime LLM calls (LW_RUNTIME=1) or when LW_STOP_GATE=off
#   * no-op when no Python file differs from the last green run (hash cache)
#   * blocks at most ONCE per stop (stop_hook_active loop guard)
#   * regenerates docs/EFFECTS.md when the effects package changed (never blocks on that)
#
# The full gate (mypy, slow tests, golden, perf) is run deliberately at milestone end — see the
# milestone-loop skill — not on every turn.
set -uo pipefail
[ "${LW_RUNTIME:-}" = "1" ] && exit 0
[ "${LW_STOP_GATE:-on}" = "off" ] && exit 0

input="$(cat 2>/dev/null || true)"
printf '%s' "$input" | grep -q '"stop_hook_active"[[:space:]]*:[[:space:]]*true' && exit 0

root="${CLAUDE_PROJECT_DIR:-$PWD}"
cd "$root" 2>/dev/null || exit 0
git rev-parse --show-toplevel >/dev/null 2>&1 || exit 0
[ -f pyproject.toml ] || exit 0

# --- anything Python changed since the last green run? -----------------------------------
# State = content hash of every tracked + untracked .py file and pyproject.toml, so commits alone
# never retrigger the gate.
cache_dir="$root/.claude/.cache"; mkdir -p "$cache_dir"
state="$(git ls-files -co --exclude-standard -- '*.py' 'pyproject.toml' 2>/dev/null \
          | sort | xargs -r sha256sum 2>/dev/null | sha256sum | cut -d' ' -f1)"
last="$(cat "$cache_dir/stop-gate.green" 2>/dev/null || echo '')"
[ "$last" = "$state" ] && exit 0
changed_py="$( { git diff --name-only HEAD -- '*.py' 2>/dev/null
                 git ls-files --others --exclude-standard -- '*.py' 2>/dev/null; } | sort -u)"

if [ -f uv.lock ] && command -v uv >/dev/null 2>&1; then RUN="uv run --quiet"; else RUN=""; fi
TO=""; command -v timeout >/dev/null 2>&1 && TO="timeout 200"

fail=""
if $RUN ruff --version >/dev/null 2>&1; then
  if ! out="$($RUN ruff check --fix src tests 2>&1)"; then
    fail="${fail}
--- ruff check (auto-fixable issues already fixed) ---
$(printf '%s' "$out" | tail -n 30)"
  fi
fi

if [ -d tests ] && $RUN python -c "import pytest" >/dev/null 2>&1; then
  out="$(PYTHONDONTWRITEBYTECODE=1 $TO $RUN python -m pytest -q -x -m "not slow" --no-header -p no:cacheprovider 2>&1)"; rc=$?
  # 5 = no tests collected (early milestones) -> fine; 124 = timeout -> report, don't block
  if [ "$rc" = "124" ]; then
    echo "stop-gate: fast tests exceeded 200 s — mark heavy tests @pytest.mark.slow." >&2
  elif [ "$rc" != "0" ] && [ "$rc" != "5" ]; then
    fail="${fail}
--- pytest -m 'not slow' -x ---
$(printf '%s' "$out" | tail -n 40)"
  fi
fi

# --- keep generated effect docs in sync (best effort) -------------------------------------
if printf '%s\n' "$changed_py" | grep -q '^src/loopwright/effects/'; then
  $RUN lw effects doc >/dev/null 2>&1 || true
fi

if [ -n "$fail" ]; then
  { echo "stop-gate: fast tier is red."
    echo "$fail"
    echo
    echo "Fix it, or if you are deliberately mid-refactor, say so in your summary and stop again."; } >&2
  exit 2
fi

printf '%s' "$state" > "$cache_dir/stop-gate.green"
exit 0
