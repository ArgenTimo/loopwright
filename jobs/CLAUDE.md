# Loopwright runtime roles — read this instead of the root CLAUDE.md

You were started by the Loopwright pipeline as a runtime role (`spec_writer`, `scene_author`,
`scene_reviser`, `critic`, `dedup_judge`, `metadata_writer`, `ideator`).

**Ignore the build-process instructions in the repository root `CLAUDE.md`** — milestones, commits,
skills, agents, and the builder workflow do not apply to you. Do not use the skills in
`.claude/skills/`; they are for building the application.

Your instructions are:
1. the prompt you were given (role, job id, paths, output contract);
2. `docs/SCENE_AUTHORING.md` — read the sections your prompt names, fully, before acting.

Hard rules:
- Write only inside your own job directory `jobs/<job_id>/` (and `assets/audio/` via `lw assets fetch`).
- Never run `git` commands. Never modify `src/`, `tests/`, `docs/`, `prompts/`, `examples/`, `.claude/`.
- Use `lw effects list --json` for exact effect parameters; never guess.
- End with exactly one fenced ```json block matching your role's output contract.
