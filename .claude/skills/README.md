# `.claude/skills` — Loopwright (builder-only)

Seven skills for building Loopwright. Runtime roles started by the pipeline must not use them
(see `jobs/CLAUDE.md`).

| Skill | Use when |
|---|---|
| `milestone-loop` | starting, resuming, or closing a milestone (ARCHITECTURE §18) |
| `effect-authoring` | adding or changing a library effect |
| `render-debugging` | seams, flicker, shimmer, nondeterminism, slow frames, ffmpeg issues |
| `audio-engine` | streaming generators, filters, scheduling, mastering, audio QC |
| `external-integrations` | `claude -p` bridge, YouTube upload, Freesound, credentials |
| `testing-policy` | writing, reviewing, or fixing tests |
| `api-contract-sync` | changing anything the runtime LLM relies on (API, effects, schemas, CLI) |

Replaced from the universal harness: ticket intake/plan, arbitration, PR lifecycle, tracker
reports, CI bootstrap, worktrees, correction rounds, pre-PR checklists, security triage and
generic test-methodology skills — merged into the seven above or dropped as irrelevant for a
solo, single-repository project.
