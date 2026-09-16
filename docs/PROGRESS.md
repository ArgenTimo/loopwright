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

## M1 — Engine core        status: in progress
DoD: Hand-written 3-layer scene renders a 120 s 4K loop; V5–V7, V10 pass; budgets met.
- [x] slice: ctx (FrameCtx/SceneCtx/stable_hash/make_rng), aperture masks (all 6 shapes), stacks/blends, Layer/PostEffect, palette + OKLab LUT quantizer with 4×4 Bayer (3.4 ms/frame @480×270), compositor, effect registry base (Effect/PostFx, IntCycles/DivisorFrames/RampName/BBox), SceneSpec schema, scene loader, SceneSource, checks/contracts helpers — committed
- [x] slice: periodic primitives (osc/tri/saw/scroll/step/smooth_loop_noise/loop_noise_field/schedule/divisors), sprites + SpriteBank + blit — committed
- [ ] slice: parallel render (spawn pool), ffmpeg export (loop clip, concat mux, ffprobe), preview artifacts — subagent in flight (owns engine/render.py, export.py, preview.py)
- [ ] slice: visual checks V1–V14 + reports schema + static AST scan — subagent in flight (owns checks/visual.py, static.py, report.py, schema/reports.py)
- [ ] slice: effects sky_gradient, starfield, aperture_frame + generic contract tests + effects doc — subagent in flight (owns effects/sky.py, stars.py, aperture.py, doc.py)
- [ ] slice: core unit/property tests — subagent in flight (tests/engine/*, tests/schema/test_spec.py, tests/checks/test_contracts.py)
- [ ] integrate: CLI already wired (preview/check/effects list|doc/spec validate); run `lw effects doc`; DoD render of a hand-written 3-layer 120 s 4K loop + budgets; full gate
Known issues: session restarts kill in-flight subagents and their uncommitted work is lost — commit each slice as soon as it is green.

## M0 — Skeleton        status: done (2026-09-16)
DoD: `lw status` works; fast tier green.
- [x] spec extended with UI (§21, CANCELLED, `lw ui`, M8)
- [x] pyproject (uv, hatchling), package layout per ARCHITECTURE §5, ruff + mypy (strict on engine/audio/schema) + pytest markers, Makefile `ci`
- [x] config loader (`loopwright.toml` → pydantic `Config`), `paths.py` root discovery (`LW_ROOT` / walk-up), logging, SQLite (`jobs`, `events`, `registry`, `quota`, `assets_pending`, `meta`, WAL)
- [x] typer CLI with all §15 commands (stubs exit 1 naming their milestone); `lw new --run-until none`, `lw status [job] [--json]`, `lw --version` work
- [x] `docs/DECISIONS.md` D-001…D-004
Gate: ruff ok · mypy ok (3 files) · pytest 12 passed (fast tier 0.4 s)
Evidence: `uv run lw status` → "no jobs yet — try: ..."; `uv run lw new "..." --run-until none` → created <id> (CREATED)
Known issues: none
