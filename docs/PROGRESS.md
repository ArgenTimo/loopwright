# Loopwright — progress

**Status: complete (2026-09-20).** All eight milestones are closed. One DoD item is blocked on
credentials the human must supply: a real YouTube upload (M6). Everything else is implemented,
tested and demonstrated end to end against the real `claude` CLI.

Final gate (2026-09-20, `uv run pytest` + `ruff` + `mypy` + `lw effects doc --check`):

| Check | Result |
|---|---|
| pytest (fast + slow + golden + perf) | **2030 passed, 24 skipped, 0 failed** in 9 m 16 s |
| ruff check / format | clean, 192 files |
| mypy | clean, 79 source files (every package; strict on engine, audio, schema) |
| `lw effects doc --check` | up to date, 21 effects |

Skips are the deliberate `external` tests (real Freesound, real YouTube, real `claude`) and
schema-random effect parameter sets rejected by cross-field validation.

Execution order used: M0, M1, M2, M3, M4, M5, M8, M6, M7 (M6 and M8 overlapped).

## M7 — Hardening        status: done (2026-09-20)
DoD: Kill -9 at each stage and `lw run` resumes correctly; WAITING_QUOTA backoff; `lw gc`; docs sync.
- [x] **kill -9 resume**: `tests/pipeline/test_kill9_resume.py` SIGKILLs a real `lw run` subprocess inside SPEC, AUTHOR, CHECK, CRITIQUE, AUDIO_QC and METADATA, then resumes to AWAITING_APPROVAL with every artifact present, ≤ 4 extra LLM calls and no duplicated critique rounds; a stale `flags.runner_pid` does not block the resume. 7 passed, stable over two runs.
- [x] **WAITING_QUOTA backoff** (D-029): 30 min doubling to a 5 h cap, a CLI reset hint wins, `quota_attempts` cleared on the first success — **verified three times against the real subscription limit** during the M4 acceptance, each resuming from the right stage.
- [x] **auto-resume**: the UI worker's scheduler tick resumes parked jobs once `quota_due(job)` has passed.
- [x] **`lw gc`**: dry run by default, `--apply` deletes `render/` of SCHEDULED jobs and `render/` + `preview/` of REJECTED/FAILED jobs older than `--older-than`; live and young jobs untouched; `spec.json`/`scene/` never touched (I8). 16 tests.
- [x] **docs sync**: ARCHITECTURE §8.2, §8.5, §10.1–§10.3, §12, §13, §14, §15, §21 and SCENE_AUTHORING §5, §7.4, §12, §14 brought in step with the code; `docs/EFFECTS.md` regenerated; mypy extended from 3 packages to all 79 source files.
- [x] **credential safety**: no test can read or write the human's real credential paths (D-038, found because one had).

## M6 — Final render, thumbnail, metadata lint, YouTube upload        status: done except the real upload (2026-09-20)
DoD: One real private scheduled upload succeeds; `publish/upload.json` recorded. **Blocked on a YouTube OAuth client secret** (degradation per run brief §5: implemented against a stateful fake + recorded-shape fixtures).
- [x] RENDERING: loop clip → full-length audio with final QC (A10 fails on pending assets) → concat mux → `reports/render_qc.json` R1–R7; input-digest caches (`render/loop.json`, `render/audio.json`) so a repackage costs ~1.6 s; cancel deletes every `*.part`
- [x] PACKAGED: thumbnail (frame at `thumbnail_phase`, ×4 nearest to 1920×1080, JPEG ≤ 2 MB) + metadata lint M1–M7 + `publish/metadata.json` (the `videos.insert` body); packaging retitles to the rendered duration (D-039)
- [x] UPLOADING: resumable chunked upload (64 MB), 5xx/429 backoff, quota reserved before the call, lost-response recovery via `Content-Range: bytes */size` that never blind-re-uploads, `publish/upload.json`, registry marked scheduled
- [x] `lw render [--hours]`, `lw upload [--publish-at]`
- [ ] **real upload** — needs the human's OAuth client (see README "Credentials")
Gate: ruff ok · mypy ok · pytest tests/publish+tests/pipeline 207 fast + 25 slow passed
DoD evidence: real ffmpeg render `3840x2160 h264/yuv420p bt709/bt709/bt709 60.00s audio=aac 48000Hz 2ch 256kbps 15.0MB wall=11s` (tiny spec) and the 1 h acceptance render above; upload state machine RENDERING → PACKAGED → UPLOADING → SCHEDULED against the fake, incl. quota refusal and lost-response recovery.
Not verified automatically: the real YouTube API, and how the file looks and sounds after YouTube's transcode.

## M8 — Local UI        status: done (2026-09-20)
DoD: see ARCHITECTURE §18 M8 (API tests, cancellation tests, manual acceptance with the real CLI incl. ffprobe evidence).
- [x] FastAPI app + in-process pipeline worker (one active job, FIFO queue, WAITING_QUOTA auto-resume tick) + SSE events + allowlisted file serving + `lw ui [--port] [--open]`, bound to 127.0.0.1 only
- [x] static frontend: 16:9 pixelated viewport that fills the window, stage chip + progress bar, looped muted preview with mute toggle, composer (Enter submits) with Start/Revise/Resume precedence (D-034), Stop, Save video popover, Upload shown only with credentials, job-history drawer, Details drawer (spec, palette swatches, layers plan, critic scores, check + audio QC tables, pending assets, LLM log, errors), toasts, quota banner. No build step, no npm, no CDN.
- [x] (a) API journey test: create → SSE stage sequence → preview artifact → revise → stop → resume → render → download
- [x] (b) cancellation: stop during AUTHOR kills the fake CLI process group (pid and grandchild gone, workspace kept); stop during a render leaves no `final.mp4` and no `*.part`; resume completes
- [x] (c) **manual acceptance with the real CLI** — evidence below
Gate: ruff ok · format ok · mypy ok (79 files, every package) · tests/ui 96 fast + 6 slow passed
Manual acceptance evidence (worktree `scratchpad/accept`, job `20260919-night-shift-orbital-observatory-8cfc`, prompt "night shift in an orbital observatory, for focus"):
  `uv run lw ui --port 8795` → `/` 200, `/api/capabilities` `{"youtube": false, "freesound": false}` (correct: no credentials), job listed with `has_preview: true`, `preview/preview.mp4` served and playable by the viewport
  Save video → 1 h through the UI (`POST /api/jobs/{id}/render {"hours": 1}`) → RENDERING → PACKAGED
  `ffprobe render/final.mp4`: **3840x2160, h264, yuv420p, bt709/bt709/bt709, aac 48000 Hz 2 ch 257 kbps, duration 3600.000000 s** (within ±1 s), 319 MB
  `reports/render_qc.json` 7/7 (R1–R7 incl. faststart `moov@36`), `reports/metadata_lint.json` 7/7
  Download: `GET /files/jobs/{id}/render/final.mp4?download=1` → 206 with `content-disposition: attachment`, `accept-ranges: bytes`; thumbnail served 200 (224 KB); `../../loopwright.toml` → 404 (traversal refused)
Defects this acceptance found and fixed: concurrent job creation tripping the sandbox (D-036), the critic exhausting its turn budget (D-037), a test's fake YouTube token in the real home directory (D-038), Save-video-for-1-h always failing the metadata lint (D-039).
Not verified automatically: whether the UI is pleasant to drive, and how the scene looks and sounds — a human has to judge both.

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

## M4 — LLM bridge, roles, contracts, sandbox, critique loop        status: done (2026-09-20)
DoD: `lw new "..." --run-until approval` completes end-to-end with the real CLI.
- [x] bridge: `claude -p`, prompt on stdin, `--tools ""` for tool-less roles, env scrubbing (H2), own process group with group kill, hard timeout, quota table + reset hints, one contract retry via `--resume`, per-attempt JSON logs (D-027)
- [x] 7 prompt templates + roles table; every template rendered, its contract example validated, and run through the bridge against the fake CLI
- [x] stages SPEC → DEDUP → AUTHOR → CHECK → CRITIQUE → AUDIO → AUDIO_QC → METADATA → AWAITING_APPROVAL; sandbox verification with quarantine; WAITING_QUOTA / CANCELLED / FAILED resume; human gate
- [x] **acceptance run 1 with the real CLI** — completed to AWAITING_APPROVAL
Gate: ruff ok · mypy ok (79 files) · tests/llm 138 passed · tests/pipeline 113 fast + slow passed
DoD evidence (`scratchpad/accept`, prompt "night shift in an orbital observatory, for focus", 5 resumes across quota windows, ~45 min of model time):
  The model invented its own concept `ring-plane-observatory-night-shift` (observatory in the ring plane of a gas giant), 7 ramps, 12 layers, 163 lines of scene.py + 65 of audio.py that build, render and pass the checks.
  LLM calls: spec_writer ok (15 turns) · scene_author ok (45) · critic ok (17) · scene_reviser ok (26, ×3) · metadata_writer ok → title "Ring Plane Observatory · 8 Hours Deep Focus Ambience (Pixel Art)".
  Critique rounds 1–3 all scored overall 6 and returned `revise`, so the job reached AWAITING_APPROVAL with `flags.critic_unresolved = true` exactly as §10.5 specifies. Audio QC 11/11. Evidence: docs/evidence/m4_accept1_*.
  **WAITING_QUOTA verified for real** three times (subscription limits), each resuming from the right stage with `lw run` (exit code 4 while parked).
  Roles exercised against the real CLI: spec_writer, scene_author, scene_reviser, critic, metadata_writer.
  **ideator** (2026-09-21, `uv run lw ideas --n 6 --json`, 52 s): six concepts, every one with a valid canonical `dedup_text`, none dropped by the similarity filter — e.g. "a forest fire lookout tower at blue hour, fog pouring over ridge after ridge", "a cave mouth behind a thin waterfall", "a boathouse doorway on a still lake at golden hour", "a tent flap open on a heather moor". Evidence: docs/evidence/m5_ideas_real.json.
  **acceptance run 2** (2026-09-21, 49 min, "rain on the window of a small mountain hut at night, for sleep"): completed to AWAITING_APPROVAL. Purpose **sleep** — a different loudness target and motion band from run 1 — and a completely different effect set: `rain_streaks`, `glass_droplets`, `fog_band` ×2, `light_shafts`, `silhouette_band` ×2, `light_spill`, `interior_silhouettes`. CHECK 14/14, audio QC 11/11, title "Mountain Hut Window in the Rain · 8 Hours Sleep Ambience (Pixel Art)". Critique rounds 1–3 all overall 6 → `critic_unresolved`. Evidence: docs/evidence/m4_accept2_*.
  **acceptance run 3** (2026-09-21): a deliberate near-duplicate of run 2, to exercise `dedup_judge` against the real CLI — see M5.

**The headline finding of the acceptance runs.** Both completed runs produced *structurally correct*
videos — seamless loop, all 14 visual checks, all 11 audio checks, valid metadata, a real 4K file —
and both were judged **overall 6 by the critic in every one of the three rounds**, so both reached
the gate with `critic_unresolved`. Reading run 2's contact sheet myself, the critic is right and
specific: `light_shafts` render as huge saturated diagonal streaks across the whole window in a
*sleep* scene, the rain the concept is named after is barely visible, the ridge is one flat pale
mass, and the aperture covers only ~49 % of the frame. Three reviser rounds fixed none of it.

So the system reliably produces videos that are *correct*; it does not yet reliably produce videos
that are *good*. The machinery that would close the gap is the same one that took the golden scene
from 6 to 8 in M2: someone reading the critic's concrete fix hints and acting on them. Worth trying
next — attach the offending preview crops to the reviser's prompt, raise its budget, or fold these
two runs' failure patterns into SCENE_AUTHORING §4 (a post effect overpowering a calm scene; the
named subject of a concept not actually being visible).

Not verified automatically: whether an authored scene is beautiful — the critic said no twice, which
is the honest answer.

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
