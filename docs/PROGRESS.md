# Loopwright — progress

Living checklist maintained by the builder (see `milestone-loop` skill). Newest milestone on top.
Execution order for this build run (ARCHITECTURE §18): M0, M1, M2, M3, M4, M5, M8, M6, M7.

## M7 — Hardening        status: in progress
DoD: Kill -9 at each stage and `lw run` resumes correctly; WAITING_QUOTA backoff; `lw gc`; docs sync.
- [x] **kill -9 resume**: `tests/pipeline/test_kill9_resume.py` SIGKILLs a real `lw run` subprocess inside SPEC, AUTHOR, CHECK, CRITIQUE, AUDIO_QC and METADATA (kill window widened deterministically via the fake CLI's delay), then resumes to AWAITING_APPROVAL with every artifact present, ≤ 4 extra LLM calls and no duplicated critique rounds; a stale `flags.runner_pid` does not block the resume. 7 passed, stable over two runs (88 s).
- [x] **WAITING_QUOTA backoff** in the runner (D-029): 30 min doubling to a 5 h cap, a CLI reset hint wins (clamped 60 s–5 h), `quota_attempts` cleared on the first success. Verified for real in acceptance run 1.
- [x] **`lw gc`** (`pipeline/gc.py`): dry run by default, `--apply` deletes `render/` of SCHEDULED jobs and `render/` + `preview/` of REJECTED/FAILED jobs older than `--older-than`; live and young jobs untouched; `spec.json`/`scene/` never touched (I8). 16 tests.
- [ ] auto-resume of WAITING_QUOTA jobs on a scheduler tick (lands with the M8 worker)
- [ ] final docs sync pass + full gate

## M6 — Final render, thumbnail, metadata lint, YouTube upload        status: code complete, DoD blocked on credentials (2026-09-20)
DoD: One real private scheduled upload succeeds; `publish/upload.json` recorded (degrades to fake + fixtures if no OAuth client).
- [x] slice: RENDERING stage — loop clip + full-length audio (+ full-file §8.5 QC, A10 blocks on pending assets) + concat mux + `reports/render_qc.json` R1–R7; cached by input digest (D-035), cancel leaves no `final.mp4`/`*.part` (D-038 overrides)
- [x] slice: packaging — `publish/thumbnail.py` (1920×1080 nearest, JPEG ≤ 2 MB) + `publish/metadata.py` lint M1–M7 + `publish/metadata.json` payload; runs as the tail of RENDERING (D-034)
- [x] slice: YouTube upload — `publish/youtube.py` (OAuth token 0600, resumable insert, backoff, 429/403 classes, quota reserved before the call), UPLOADING stage → SCHEDULED + registry `scheduled` + `jobs.video_id`; lost-response recovery (D-037)
- [x] CLI `lw render <job> [--hours] [--json]`, `lw upload <job> [--publish-at] [--json]`; docs §11.2/§14/§15 synced
- [ ] DoD: one real upload — needs an OAuth client secret from the human (nothing on this machine)
Gate: ruff ok · format ok · `uv run mypy` ok (29 files) · mypy publish+pipeline: 0 new errors (2 pre-existing `mark_job` Literal errors in runner.py/review.py) · `pytest tests/publish tests/pipeline -m "not slow"` 207 passed, 1 skipped (external), 67 s · `-m slow` 25 passed, 254 s
Evidence (real ffmpeg/ffprobe, `pytest tests/publish/test_render_stage.py -s`):
  `M6 render: 3840x2160 h264/yuv420p bt709/bt709/bt709 60.00s audio=aac 48000Hz 2ch 256kbps size=15.0MB wall=11s`
  (320×180 ×12, 8 fps, 60 s loop = 480 frames, 4 workers, `-preset ultrafast -crf 28`; a re-render with warm loop+audio caches took 1.6 s)
Test-infrastructure changes M6 forced (all flagged): `tests/pipeline/conftest.py::fast_heavy` now also stands in for
  `render.encode_loop_clip/render_job_audio/concat_mux/render_qc` and `package.make_thumbnail` — without it a fast-tier
  test that reaches RENDERING really encodes a 4K loop and really renders `spec.duration_hours` of audio (one did, for
  16 minutes, before this landed); `tests/fakes/fake_claude.py` now puts the production note in its `PublishPlan` (M5);
  `test_render_stage_is_m6_and_never_marks_the_job_failed` was an explicit M4 placeholder ("RENDERING is not
  implemented") and is now `test_rendering_is_entered_only_after_approval_and_leads_to_packaged`.
Not verified automatically: the real YouTube API (no OAuth client on this machine — fake with recorded-shape fixtures only, `external` test present); how the final file looks/sounds on YouTube after transcoding; `-preset slow` timing at production length (the M1 DoD measured 21 s for a 120 s 4K loop clip).
Known issues: none open.

## M8 — Local UI        status: in progress (two subagents in flight: backend + frontend)
DoD: see ARCHITECTURE §18 M8 (API tests, cancellation tests, manual acceptance with real CLI incl. ffprobe evidence).
- [ ] slice: FastAPI app + worker + SSE events + file serving
- [ ] slice: cancellation (tokens, process groups, atomic outputs) + CANCELLED state + `lw stop`
- [ ] slice: frontend (viewport, bottom bar, drawers, toasts, quota banner)
- [ ] slice: API tests with TestClient + fake claude; cancellation tests
- [ ] manual acceptance with real CLI (evidence recorded here)
Known issues:

## M5 — Dedup registry + judge + ideator        status: done (2026-09-19)
DoD: Near-duplicate prompt is rejected; distinct prompt passes.
- [x] embeddings: `hashing-v1` field-weighted fallback (no downloads) + sentence-transformers path; per-embedder thresholds calibrated from a labelled fixture set (D-032)
- [x] SQLite registry store (embedder column, statuses, tuple key, migrations) + `Registry.similar/add/update_status`
- [x] decision order score → tuple → judge → register; `dedup_judge` role wired; own-job exclusion; rejected candidates never registered
- [x] `lw registry similar|add-external`, `lw ideas [--n] [--purpose] [--create]` with ideator + similarity filtering
- [x] status mirrored from runner and human gate (D-033) with a job-state safety net
Gate: ruff ok · mypy ok · pytest tests/registry+tests/pipeline 138 passed; full fast tier 1743 passed, 23 skipped
DoD evidence (`tests/registry/test_pipeline_dedup.py`, fake CLI): job A registers its concept; job B with a reworded identical `dedup_text` → REJECTED at DEDUP naming A's slug; job C (rainy train window, differs on 5 axes) → passes and is registered. Calibration ranges printed by `tests/registry/test_calibration.py`: duplicates 0.720–0.988, distinct −0.005–0.885.
Not verified automatically: the MiniLM path (extra not installed, `external` test); whether the judge's taste matches a human's in the 0.70–0.92 band.

## M4 — LLM bridge, roles, contracts, sandbox, critique loop        status: in progress
DoD: `lw new "..." --run-until approval` completes end-to-end on 3 different prompts with the real CLI.
- [x] shared contracts: llm/contracts.py (AuthorReport, Critique + computed_pass, DedupVerdict, IdeaList), pipeline/context.py (RunContext: cancel token + event emitter) — committed
- [x] bridge (`claude -p`, stdin prompt, `--tools ""` for tool-less roles, env scrubbing, process group kill, timeout, quota table + reset hints, one contract retry via --resume, per-attempt logs) + fake `claude` executable (role-aware scenario queue) — 50 tests, 1 real-CLI call verified
- [x] prompts/*.md.j2 (7 roles + `_shared.j2`) + llm/roles.py; every template rendered, contract example validated, and run through the bridge against the fake — 89 tests
- [x] pipeline runner + stages SPEC, DEDUP (hook), AUTHOR, CHECK, CRITIQUE, AUDIO, AUDIO_QC (+ mastered excerpt + preview.mp4), METADATA, AWAITING_APPROVAL; sandbox with quarantine; WAITING_QUOTA/CANCELLED/FAILED resume; crash-resume tested at all 8 stages (before/after work); review/approve/reject/revise/stop — 100 fast + 4 slow tests
- [x] integrated: fast tier 1703 passed in 138 s; mypy clean (strict set + pipeline/llm)
- [~] acceptance run 1 (real CLI, isolated worktree, 25 min wall): prompt "night shift in an orbital observatory, for focus"
      · spec_writer ok (15 turns, 335 s) → its OWN concept `ring-plane-observatory-night-shift`: observatory in the ring plane of a gas giant, 7 ramps, 12 layers (sky_gradient, starfield, celestial_body, moving_silhouette, silhouette_band, point_lights, particles, aperture_frame, light_spill, interior_silhouettes, indicator_leds, vignette)
      · scene_author ok (45 turns, 694 s) → 163 lines scene.py + 65 lines audio.py that build, render and pass checks
      · critic ok (17 turns, 184 s) → overall 6, verdict revise, 7 issues (composition 6, readability 6, palette 7, motion_calm 7, pixel_integrity 8, concept_fidelity 6, atmosphere 6)
      · audio QC 11/11 passed (A9 advisory warning)
      · scene_reviser hit the subscription usage limit → job correctly entered **WAITING_QUOTA** with `quota={stage: CRITIQUE, retry_at: 2026-09-20T02:00:00Z, attempts: 1}`; `lw run` exit code 4. This verifies the degradation path itself (run brief §5).
      Evidence kept: docs/evidence/m4_accept1_{contact.png,spec.json,scene.py,critique.json}. Roles exercised for real so far: spec_writer, scene_author, critic, scene_reviser (4 of 7; dedup_judge + ideator pending, metadata_writer pending).
- [ ] acceptance runs 2–3 + finish run 1 after the quota window
Known issues: brief for the agents is in the session scratchpad (m4_brief.md); if the session dies, re-derive from ARCHITECTURE §10–§11 and the interfaces in llm/contracts.py + pipeline/context.py.

## M3 — Audio engine        status: done (2026-09-19)
DoD: 8 h golden audio renders streaming < 1 GB RSS; all §8.5 checks pass.
- [x] core contracts: AudioCtx, Source/Filter/Modulator/Track/Mix (audio/ctx.py, base.py) — committed
- [x] sources, filters, Bed, streaming FLAC render, MasterChain + streaming calibration + ffmpeg ebur128 verify (byte-identical at 10/7/1.3 s blocks)
- [x] AssetLibrary + manifest, 10 procedural built-in assets, Freesound client with fake HTTP + fixtures, GranularTexture/EventTrack/RhythmTrack
- [x] audio QC A0–A10 + `run_audio_checks` + reports/audio_qc.json
- [x] CLI wiring: `lw check --audio [--seconds]`, `lw assets search|fetch|approve`
- [x] golden scene audio.py (air bed, granular hull hum + drone, rare relay clicks; procedural only): `lw check --audio --seconds 600` → all pass (A1 −17.58 LUFS, A2 −3.12 dBTP, A6 0.175, A7 0.33; A9 advisory warning); docs §8.2/§7.4 synced
- [x] pipeline/audio_render.py: full-length render (15 min calibration → stream → ebur128 verify → one correction re-render if > 1 LU off → full-file QC)
- [x] DoD evidence (`uv run python scripts/render_golden_audio.py --hours 8 --out <scratch>/golden_8h.flac`): 28 800 s rendered streaming in 861 s (33.5× realtime, single process), **peak RSS 288 MB** (< 1 GB), FLAC 48 kHz/24-bit stereo 3.9 GB, one attempt (no correction re-render needed); ffmpeg ebur128: integrated −17.6 LUFS (target −17 ± 1), LRA 1.9 LU, true peak −1.6 dBTP; full-file §8.5 QC 10/10 (A1 −17.59, A2 −1.6, A3 0.0 s, A4 0.0, A5 0.77 LU, A6 0.198, A7 0.332, A8 4e-7, A10 0; A9 advisory warning) → examples/orbital_observatory/reports/audio_qc.json. Evidence file deleted afterwards (disk).
Gate: ruff ok · mypy ok (29 files, audio strict) · pytest 1647 passed, 22 skipped in 212 s (slow/golden/perf included; tests/pipeline excluded — M4 agent mid-work)
Not verified automatically: how it sounds — timbre of the drone and procedural clicks, reverb character, fatigue over hours (human listening gate); real Freesound API (no key → fake HTTP + fixtures only, `external` test present).
Known issues: FREESOUND_API_KEY absent → real fetch marked external/untested (degradation per run brief §5). Render speed 33–45× realtime on a loaded desktop (internal 40× target not always met; no DoD impact: 8 h ≈ 15 min).

## M2 — Effect library v1 + golden scene        status: done (2026-09-17)
DoD: All library tests green; golden scene passes all visual checks; `docs/EFFECTS.md` generated; V8/V12 calibrated (method in DECISIONS.md).
- [x] engine: sibling lookup for cross-layer refs; palette-exact vignette; `illumination`, `inner_px`, `rivet_size`, clustered city lights added during the critic loop
- [x] all 21 library effects (§7.7 table complete) with contract tests (defaults, EXAMPLES, 3 schema-random sets → shape/purity/closure/two-instance + cross-process determinism/schema/perf), persisted `cost_ms` (`effects/_costs.json`, max 6.8 ms bloom_lite, planet 3.5 ms), `docs/EFFECTS.md` regenerated
- [x] golden scene `examples/orbital_observatory/` (spec.json + scene/scene.py, 10 layers) — render-critic rounds (fresh session each): G1 overall 6 → G2 7 → G3 7 → **G4 8, all scores ≥ 7, verdict pass**; goldens stored in tests/golden/orbital_observatory (8 keyframes, exact-match test + all-checks test)
- [x] V8 motion bands + V12 threshold calibrated (scripts/calibrate_checks.py, D-023): sleep ≤ 2.6e-4, focus ≤ 4.9e-4, relax ≤ 2.54e-3 (floor 1e-6), focal_min_contrast 0.20
- [x] docs sync: SCENE_AUTHORING §14 now embeds the real spec.json/scene.py, §5 notes the smooth_loop_noise key rule; EFFECTS.md regenerated
Gate: ruff ok · format ok · mypy ok (17 files) · `lw effects doc --check` ok · pytest 1290 passed, 20 skipped (schema-random sets rejected by cross-field checks) in 104 s incl. slow/golden/perf
DoD evidence: `uv run lw check examples/orbital_observatory --visual` → 14/14 passed, no warnings (V8 1.6e-4 in [1e-6, 4.9e-4], V12 0.40 ≥ 0.20, draw 19 ms/frame); `uv run pytest -m golden` → 9 passed; critic G4 JSON in the session log (scores composition 8, readability 8, palette 8, motion_calm 8, pixel_integrity 8, concept_fidelity 9, atmosphere 7)
Not verified automatically: the loop in motion (only sheets and keyframes were judged); taste beyond the rubric.
Known issues carried forward:
- Critic G4 minor hints not applied (D-024): tighter city clusters, planet_day[0] vs planet_night[2] value clash near the terminator, stronger console rim/spill, seat headrest step, fewer plus-stars.
- Vignette snapping can pick a near-black from another ramp in the corners (D-022).
- `water_surface` deep bands show topographic ridge outlines at large noise octaves (E3 note); revisit when a water scene is authored.
- Test palettes alias missing default ramp names; effects' default ramp names (sky, fog, water, rain, glass, caustic, shaft) must exist in a real spec's palette — spec_writer guidance for M4.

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
