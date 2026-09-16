---
name: milestone-loop
description: How to start, execute and close a Loopwright milestone (docs/ARCHITECTURE.md §18) as a solo builder — plan in PROGRESS.md, vertical slices, commit to main, fast gate while iterating, full gate + DoD evidence at the end, short report. Use at the start of a build session, when resuming work, and when you believe a milestone is done. Builder-only; not for runtime roles.
---

## Start
1. Read `docs/PROGRESS.md`. If the milestone has no section yet, add one:
   ```md
   ## M2 — Effect library v1 + golden scene        status: in progress
   DoD: <copy the "Done when" cell from §18>
   - [ ] slice: particles effect + contract tests
   - [ ] slice: golden scene renders, all V-checks pass
   Known issues:
   ```
2. Read every ARCHITECTURE section the milestone touches. Don't re-read the whole doc each time.

## Execute
- Order slices so something renders or runs end to end as early as possible.
- Per slice: code → tests (`testing-policy`) → `uv run pytest -m "not slow" -x` → commit
  → tick the box in PROGRESS.md.
- The Stop hook runs the fast tier for you; if it blocks, fix it or state explicitly why the tree
  is intentionally red mid-refactor.
- Spec gap → decide → `docs/DECISIONS.md` entry:
  ```md
  ### D-014 · 2026-09-20 · Noise field uses FFT volume, not OpenSimplex 4D
  Why: 40× faster setup, periodic in time by construction. Alternative rejected: noise4 per pixel (too slow at 480×270).
  Consequence: field resolution capped at grid×t_slices; fine detail comes from octaves.
  ```
- Commit freely, push at least when a slice is green. No branches needed.

## Close (the milestone is "done" only after all of this)
1. **Full gate**, real numbers recorded:
   ```bash
   uv run ruff check . && uv run ruff format --check .
   uv run mypy src/loopwright/engine src/loopwright/audio src/loopwright/schema
   uv run pytest                      # includes slow, golden, perf
   ```
2. **DoD evidence**: run the exact command that demonstrates the "Done when" cell (e.g. render the
   loop, `lw check`, end-to-end `lw new`). Save outputs or paths.
3. Docs: `uv run lw effects doc` if effects exist; `api-contract-sync` if contracts changed.
4. PROGRESS.md: status `done`, date, evidence paths, known issues carried forward.
5. Commit + push. Stop and report — do not start the next milestone.

## Report to the human (short)
```
M<n> done | partial
Gate: ruff ok · mypy ok · pytest 412 passed, 0 failed (slow 38, golden 8, perf 21)
DoD evidence: <command> → <result/path>
Decisions worth a look: D-014, D-017
Not verified automatically: <visual taste of X, audio listening, behaviour on 4-core machine, ...>
Next: M<n+1> — <one line>
```
"Not verified automatically" is never empty for milestones that render or play something.
