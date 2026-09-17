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

## M2 — Effect library v1 + golden scene        status: in progress
DoD: All library tests green; golden scene passes all visual checks; `docs/EFFECTS.md` generated; V8/V12 calibrated (method in DECISIONS.md).
- [x] engine: sibling lookup for cross-layer refs (`point_lights.attach_to`, `light_spill.source_layer`, `water_surface.reflect_layers`)
- [x] all 21 library effects registered with contract tests (defaults, EXAMPLES, schema-random sets; purity/closure/shape/determinism/perf), persisted `cost_ms` (`effects/_costs.json`), `docs/EFFECTS.md` regenerated
- [x] golden scene spec.json (examples/orbital_observatory, validated) + golden image test scaffold (tests/golden, `--update-golden`)
- [ ] golden scene scene.py + render-critic iterations until overall ≥ 8; store goldens — rounds: G1 overall 6 → G2 overall 7 → G3 pending (fixes: planet illumination param + darker/warmer day ramp, clustered city lights, directional palette-exact light_spill, palette-snapping vignette, console preset, rivet_size)
- [ ] V8 motion band + V12 focal threshold calibration (method + numbers in DECISIONS.md)
- [ ] docs sync: EFFECTS.md regenerated, SCENE_AUTHORING §5/§14 vs real param names (api-contract-sync)
Known issues:

## M1 — Engine core        status: done (2026-09-16)
DoD: Hand-written 3-layer scene renders a 120 s 4K loop; V5–V7, V10 pass; budgets met.
- [x] ctx/aperture/stacks/layers, palette + OKLab LUT quantizer with fixed Bayer dither (exact palette colors exempt, D-010), compositor, effect registry, SceneSpec schema, scene loader, SceneSource
- [x] periodic primitives + hypothesis property tests, sprites + shared sprite bank (7 sprites)
- [x] parallel render (spawn pool, cancel token), ffmpeg export (loop clip, concat mux, ffprobe), preview artifacts (contact/motion/seam sheets, key_k.png, preview.mp4)
- [x] visual checks V1–V14 + `reports/check.json` schema + static AST scan
- [x] effects `sky_gradient`, `starfield`, `aperture_frame` + generic contract tests (defaults, EXAMPLES, 3 schema-random sets; purity/closure/shape/determinism/perf) + `docs/EFFECTS.md`
- [x] CLI: `lw preview`, `lw check --visual`, `lw effects list|doc [--check]`, `lw spec validate`
Gate: ruff ok · format ok · mypy ok (17 files) · `lw effects doc --check` ok · pytest 554 passed in 74 s (slow/perf included), fast tier 544 in 24 s
DoD evidence (`tests/engine/test_m1_dod.py`, 480×270/12 fps/120 s, sky+stars+frame):
  `lw check --visual` → 14/14 passed (V8/V12 warnings: uncalibrated), draw 6.6 ms/frame (budget 120), V5 determinism ok, V7 ratio 3.86 accepted via D-013 (seam ≤ max consecutive step)
  `lw preview` → 2.6 s (budget 90 s); `encode_loop_clip` → render/loop.mp4 3840×2160 h264 yuv420p bt709/bt709/bt709 120.00 s, 0.8 MB, 21 s (budget 15 min); concat 130 s in 0.4 s
  Contact sheet viewed: viewport bevel + rivets, twinkling stars, void gradient render as intended.
Not verified automatically: how the loop looks in motion (only sheets were viewed); the preview.mp4 was ffprobed, not watched.
Known issues carried to M2:
- `sky_gradient` snaps to ramp entries before quantization → hard bands on a 3-color ramp (visible in the DoD contact sheet); add a `dither` mode emitting interpolated values so the quantizer dithers the transition.
- `starfield` twinkle makes per-frame change a few discrete pixel flips; V7 needed the D-013 relaxation — revisit when calibrating V8.
- V8 motion bands and V12 focal threshold are uncalibrated (M2 task).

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
