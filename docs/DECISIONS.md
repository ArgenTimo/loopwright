# Loopwright — decision log

Append-only. One entry per decision that someone could reasonably have made differently.

Format:
```
### D-001 · YYYY-MM-DD · <decision in one line>
Why: <reason>. Alternative rejected: <what and why>.
Consequence: <including the downside>.
```

### D-001 · 2026-09-16 · Local UI stack: FastAPI + uvicorn, static vanilla-JS frontend, one process with the pipeline worker
Why: zero build step, one dependency family, SSE is trivial in Starlette, the pipeline worker can share the process (and the SQLite connection pool) with the server. Alternative rejected: separate worker process (extra IPC for cancellation and progress) and any Node-based frontend (build step, toolchain drift).
Consequence: the UI process must keep the event loop free — stages run in a worker thread and heavy work in subprocesses; only one UI instance should run per repo (worker exclusivity is enforced by a DB lease).

### D-002 · 2026-09-16 · Environment recorded for this build
Why: M0 requires it. Python 3.12.10 (uv-managed; system 3.12.3 also present), uv 0.9.3, ffmpeg/ffprobe 6.1.1-3ubuntu5 with libx264 and native aac encoders, 16 CPU cores, 30 GB RAM, ~59 GB free disk, `claude` CLI 2.1.273. Relevant flags verified in `claude --help`: `-p/--print`, `--output-format text|json|stream-json`, `--model <alias|id>`, `--max-turns`, `--allowedTools/--allowed-tools`, `--resume <session-id>`, `--append-system-prompt`, `--input-format text|stream-json` (prompt on stdin supported in print mode), `--permission-mode`, `--permission-prompts host|none`, `--json-schema`, `--no-session-persistence`.
Consequence: render worker default stays 8 (H4) but the machine has 16 cores; disk is 94 % full, so `lw gc` and deleting `render/` after acceptance matter.

### D-003 · 2026-09-16 · Render duration is a render-time parameter (1/3/8/10 h), independent of spec.duration_hours
Why: the UI Save-video popover and the M8 acceptance need a 1 h render; `SceneSpec.duration_hours` stays `3|8|10` (it drives metadata/title). Alternative rejected: adding 1 to the spec literal (would let the spec_writer pick a 1 h video).
Consequence: `lw render <job> [--hours]` and `POST /api/jobs/{id}/render {hours}` store the override in `flags.render_hours`; metadata lint uses the actual rendered hours for the title duration check.

### D-004 · 2026-09-16 · Job id uses a provisional slug from the prompt; the spec slug is stored separately
Why: §11.2 names workspaces `<YYYYMMDD>-<slug>-<4hex>` but the slug is only known after SPEC. The workspace must exist before SPEC (input.json, llm/ logs). Alternative rejected: renaming the directory after SPEC (breaks resumability and logs referencing the path).
Consequence: `jobs.id` keeps the prompt-derived slug; `jobs.slug` is overwritten with `spec.slug` at the end of SPEC and is what `lw status`, the registry and the UI display.
