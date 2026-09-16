# Loopwright — progress

Living checklist maintained by the builder (see `milestone-loop` skill). Newest milestone on top.
Execution order for this build run (ARCHITECTURE §18): M0, M1, M2, M3, M4, M5, M8, M6, M7.

## M7 — Hardening        status: not started
DoD: Kill -9 at each stage and `lw run` resumes correctly; WAITING_QUOTA backoff; `lw gc`; docs sync.
- [ ] slice: crash-resume test at every stage (fakes)
- [ ] slice: WAITING_QUOTA scheduler backoff (30 min → 5 h cap) + tests
- [ ] slice: `lw gc`
- [ ] slice: docs sync pass (api-contract-sync), README "How to use"
Known issues:

## M6 — Final render, thumbnail, metadata lint, YouTube upload        status: not started
DoD: One real private scheduled upload succeeds; `publish/upload.json` recorded (degrades to fake + fixtures if no OAuth client).
- [ ] slice: final loop clip + concat mux + render_qc
- [ ] slice: thumbnail + metadata lint
- [ ] slice: YouTube upload (fake with state + fixtures; real if credentials)
Known issues:

## M8 — Local UI        status: not started
DoD: see ARCHITECTURE §18 M8 (API tests, cancellation tests, manual acceptance with real CLI incl. ffprobe evidence).
- [ ] slice: FastAPI app + worker + SSE events + file serving
- [ ] slice: cancellation (tokens, process groups, atomic outputs) + CANCELLED state + `lw stop`
- [ ] slice: frontend (viewport, bottom bar, drawers, toasts, quota banner)
- [ ] slice: API tests with TestClient + fake claude; cancellation tests
- [ ] manual acceptance with real CLI (evidence recorded here)
Known issues:

## M5 — Dedup registry + judge + ideator        status: not started
DoD: Near-duplicate prompt is rejected; distinct prompt passes.
- [ ] slice: embeddings (sentence-transformers) + SQLite registry store
- [ ] slice: dedup decision (reject/review thresholds, exact tuple match) + dedup_judge role
- [ ] slice: ideator role + `lw ideas`
Known issues:

## M4 — LLM bridge, roles, contracts, sandbox, critique loop        status: not started
DoD: `lw new "..." --run-until approval` completes end-to-end on 3 different prompts with the real CLI.
- [ ] slice: bridge (`claude -p`, env scrubbing, process group, timeout, quota detection) + fake claude
- [ ] slice: prompt templates + output contracts + contract tests against fake CLI
- [ ] slice: pipeline stages SPEC → AUTHOR → CHECK → CRITIQUE → AUDIO → AUDIO_QC → METADATA → AWAITING_APPROVAL
- [ ] slice: sandbox verification (paths + AST scan)
- [ ] acceptance: 3 prompts end to end with real CLI, each role exercised at least once
Known issues:

## M3 — Audio engine        status: not started
DoD: 8 h golden audio renders streaming < 1 GB RSS; all §8.5 checks pass.
- [ ] slice: AudioCtx, sources, filters, Bed, Mix, streaming FLAC writer
- [ ] slice: GranularTexture, EventTrack, RhythmTrack, asset library + manifest
- [ ] slice: mastering (calibration, limiter) + audio QC
- [ ] slice: Freesound fetch (recorded fixtures + fake; real only if key)
- [ ] slice: golden scene audio.py
Known issues:

## M2 — Effect library v1 + golden scene        status: not started
DoD: All library tests green; golden scene passes all visual checks; `docs/EFFECTS.md` generated; V8/V12 calibrated (method in DECISIONS.md).
- [ ] slice: remaining library effects with contract tests
- [ ] slice: golden scene `examples/orbital_observatory/`, render-critic iterations until overall ≥ 8
- [ ] slice: V8 motion band / V12 threshold calibration
Known issues:

## M1 — Engine core        status: not started
DoD: Hand-written 3-layer scene renders a 120 s 4K loop; V5–V7, V10 pass; budgets met.
- [ ] slice: ctx, layers, stacks, aperture, compositor, palette + quantizer
- [ ] slice: periodic primitives + property tests, sprites
- [ ] slice: parallel render, ffmpeg export, preview artifacts
- [ ] slice: effects sky_gradient, starfield, aperture_frame; visual checks V5–V7, V10
Known issues:

## M0 — Skeleton        status: in progress
DoD: `lw status` works; fast tier green.
- [x] spec extended with UI (§21, CANCELLED, `lw ui`, M8) — this session
- [ ] pyproject (uv), package layout per ARCHITECTURE §5, ruff + mypy + pytest config with markers
- [ ] config loader (`loopwright.toml`), logging, SQLite init
- [ ] typer CLI stubs for §15 commands
- [ ] `docs/DECISIONS.md` first entries (tooling choices, environment)
Known issues:
