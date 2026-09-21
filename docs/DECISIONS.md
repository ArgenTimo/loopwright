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

### D-005 · 2026-09-16 · `P.smooth_loop_noise` coefficients derive from the key alone, not from the scene seed
Why: the documented signature `smooth_loop_noise(phase, seed_key, harmonics, rolloff)` has no SceneCtx, and a hidden global seed would violate I3. Coefficients come from `make_rng(0, "smooth_loop_noise:<key>")` and are cached per (key, harmonics, rolloff). Alternative rejected: requiring `sc` (changes the documented API) or a module-level "current seed" (global state).
Consequence: two scenes using the same key get the same curve; authors wanting per-seed variation include `sc.seed` in the key. Documented in SCENE_AUTHORING §5 at the M2 doc sync.

### D-006 · 2026-09-16 · Ordered dither amplitude = 0.20 × dither_strength in sRGB units
Why: with ramp steps of ~0.1–0.2 in value, a full-strength Bayer offset of ±0.1 lets neighbouring ramp entries interleave in gradients without spraying noise on flat areas at the default 0.35. Alternative rejected: amplitude relative to local ramp spacing (needs per-pixel ramp knowledge; the quantizer is palette-global).
Consequence: `DITHER_SPREAD` is a single constant in `engine/palette.py`; revisit after the golden scene critique in M2 if gradients band or shimmer.

### D-007 · 2026-09-16 · Effect classes are their own factories; `SceneSource` is the cross-process scene description
Why: `get_effect(name)` returns the registered class (callable as `cls(name=..., stack=..., **params)`), matching the documented `E("starfield")(name=..., ...)` call form with no wrapper. Render workers and determinism checks rebuild scenes from a picklable `SceneSource` (job dir or `module:factory` + spec JSON) so no layer object ever crosses a process boundary.
Consequence: scene code is imported by file path in every worker (spawn); `effects_local` resolves because the scene dir is put on `sys.path` in `import_scene_module`.

### D-008 · 2026-09-16 · ruff excludes Markdown and prompts
Why: ruff ≥ 0.16 formats fenced Python in `*.md`, which silently rewrote the spec's illustrative code blocks. Alternative rejected: keeping docs formatter-clean (the blocks are prose, not code).
Consequence: `extend-exclude = ["*.md", "docs", "prompts", "jobs", "examples/**/scene"]` in pyproject; never run `ruff format` on docs.

### D-009 · 2026-09-16 · `Schedule.active` decides activity in integer frames; `P.tri` starts at −1
Why: float phase arithmetic made a d-frame window active for d+1 frames and let adjacent windows overlap (found by the property tests). Integer frames (`(frame − start) mod N < d`) make the §7.5 no-overlap / min-gap promise exact. `tri` now follows its documented shape (−1 at φ=0, +1 at φ=0.5) so a "breathing" motion starts at rest.
Consequence: `local_t` is quantized to 1/d steps (it was already effectively so); scene code using `tri` written against the old formula is phase-shifted by half a cycle (none exists yet).

### D-010 · 2026-09-16 · Exact palette colors are exempt from dither
Why: with a global 4×4 Bayer offset, flat areas painted in adjacent hull-ramp entries speckled (≈0.06 offset vs ≈0.06 ramp step), which the effects contract work exposed on `aperture_frame`. A pixel whose input already lies in the RGB-LUT cell of a palette color (±2/255) now keeps that color; only in-between values (gradients, blends, glows) are dithered. Still position-only and deterministic (I5). Alternative rejected: per-layer "no dither" flags (leaks quantizer concerns into scene code).
Consequence: cost ≈ +0.5 ms/frame (4.9 ms under load, budget 5); `EXACT` semantics are tied to `LUT_BITS=6`.

### D-011 · 2026-09-16 · Visual-check interpretations (from the M1 checks implementation)
Why: §12 leaves details open. Decided: V12 is warning-only and "uncalibrated" until `focal_min_contrast` is set; V9 flashes counted per 0.5 s window with sign alternation; V2 (static scan) failing blocks V3+ so unsafe code is never imported (I7), and `np.random.default_rng`, `os`, relative imports are forbidden in scene code; V4 tests only `effects_local` classes present in the built scene; V7 reports "inf" when the median consecutive diff is 0 but the seam differs; V13 details carry per-layer timings.
Consequence: `reports/check.json` always lists all 14 ids; dependents of a failed prerequisite are `passed=False, value="skipped"`.

### D-012 · 2026-09-16 · Render/export deviations from §7.8 wording
Why: `pool.imap` with chunksize>1 cannot poll the cancel token, so chunking is done in the parent (lists of frames per task); worker build failures are trapped (Pool would otherwise respawn forever); ffmpeg commands add `-hide_banner -loglevel error -y -f mp4` because output goes to `<name>.part`; `concat_mux` with `-c:v copy` may leak ≤ 2 B-frames past `-t` (duration still within ±1 s); preview labels use `phi=` (Pillow default font has no φ glyph).
Consequence: every subprocess runs in its own session and is killed as a group; partial outputs never survive a failure.

### D-013 · 2026-09-16 · V7 also passes when the seam step is no larger than the largest sampled consecutive step
Why: the M1 DoD scene (sky + twinkling stars + frame) closed exactly (V6, φ=1.0 probe identical) yet failed `seam ≤ 1.5 × median`: per-frame changes are a handful of discrete star flips, so the median is 1 flip and the seam step happened to be 4 — a value that also occurs mid-loop. A real seam (a non-closing layer) is far larger than any consecutive step. Alternative rejected: raising `seam_ratio_max` (would let real small seams through on busy scenes).
Consequence: `check.json` V7 details include `max_pair_diff`; the rule is `ratio ≤ seam_ratio_max OR seam ≤ max(consecutive)`; a static scene (median 0) passes only with a zero seam.

### D-014 · 2026-09-16 · Effect params clamp or default rather than raise where the schema cannot express the constraint
Why: the generic contract suite feeds schema-random parameter sets; cross-field constraints (color_index vs ramp length, lifetimes vs N, LED count vs region) either raise `EffectParamError` at setup (skipped by the suite) or clamp. Decided: index-like params clamp into the ramp (`interior_silhouettes`, `indicator_leds`), `silhouette_band`/`moving_silhouette` range-check `color_index` and raise, `DivisorFrames` always raise, `moving_silhouette` defaults are 240/120 frames so defaults fit the smallest N (480). Regions default to `None` (= sensible sub-box) so every effect instantiates with no params.
Consequence: authors get a clear error only for the invariant-relevant mistakes; cosmetic overshoots are silently clamped and documented in the field descriptions.

### D-015 · 2026-09-16 · Rain motion angle is quantized to integer width-traversals per loop
Why: a streak flowing at an arbitrary angle on a wrapping region cannot close: each re-entry shifts x by a non-integer fraction of the width. `rain_streaks` moves by `(kx·w, ky·h)` per loop with integer `kx = round(ky·h·tan(angle)/w)`; the stamp keeps the requested visual angle. Alternative rejected: fractional wrap with a hidden seam.
Consequence: effective flow angle differs slightly per depth layer (natural parallax); very small `speed_cycles` degrade to vertical motion.

### D-016 · 2026-09-16 · Particle kinds: drift/rise/fall wrap inside the region, orbit/wander never leave it
Why: circles or noise excursions crossing the region edge reappeared on the far side (visible pop). Orbit centres are inset by the radius and wander homes by the excursion. Alternative rejected: clipping (particles vanish at the edge — also a pop).
Consequence: `orbit_radius_px` / `wander_px` are capped by the region size at setup.

### D-017 · 2026-09-16 · Cross-layer effects set up their sibling early when it appears later in build order
Why: `point_lights.attach_to` needs the band's profile at setup; `setup` is deterministic and idempotent, so calling `band.setup(sc)` early (and again in `setup_items`) yields identical state. Alternative rejected: enforcing list order (fragile for LLM-authored scenes).
Consequence: sibling `setup` must stay idempotent (a contract test covers the two-instance determinism; the attached-lights test covers both orders).

### D-018 · 2026-09-16 · Planet shading is discrete: sea by Lambert steps, land exactly one ramp entry lighter
Why: continuous-texture shading washed out at 4 ramp levels. `celestial_body` rotates its texture by whole texels via `P.scroll` (stepped, monotonic, seamless), night side is `ramp_night[0]` plus a twilight band, city lights are 1-px dots on night-side land that rotate with the surface.
Consequence: the planet reads as pixel art rather than a shaded render; `bands > 0` blends latitude bands into the noise for gas giants.

### D-019 · 2026-09-16 · Vignette auto-reduces its step count so every band is ≥ 8 px; light_spill samples 24 px inside the aperture edge
Why: thin vignette bands quantize into visible rings; narrow spill sampling ignores the actual light near the opening. Both are constants (`MIN_BAND_PX`, `SAMPLE_PX`) rather than params to keep the authoring surface small.
Consequence: at 320×180 with large `radius` the vignette may collapse to a single band; the golden call (480×270, strength 0.3) keeps 4.

### D-020 · 2026-09-16 · Planet city lights are clustered, 2×1 bright / 1 px dim, never the ramp's lightest entry
Why: uniform 1-px lights read as a speckle cloud along the terminator (critic G2-1). `celestial_body` now picks `city_clusters` (default 40) area-uniform land centres and spreads `city_count` lights around them with `city_spread` texels; the brightest 30 % are 2×1 in the second-lightest city entry, the rest 1 px one entry darker; lights fade out where the surface normal's z < 0.25. Default 40 clusters because only ~5 % of the surface is visible night at once (10 gave mostly empty frames).
Consequence: ~19 % of the golden loop shows no city lights when a sea passes through the visible night sliver — accepted as natural.

### D-021 · 2026-09-16 · `light_spill` is directional, sampled once at φ=0, and paints exact ramp entries at alpha 1
Why: the fractional-alpha SCREEN spill was invisible and pushed every hull pixel around the opening off the palette grid, dithering the whole bezel (critic G2-2/G2-3). The spill now samples the source layer's brightness per angular sector (24) at setup, and draws stepped rings as solid ramp colors (spill ramp or lighter hull entries) where intensity ≥ one ramp step. Static by design → no flicker; `pulse_cycles` optionally moves the ring index by ±1.
Consequence: the spill overwrites bevel rings and rivets inside its lit wedge (reads as lit bevel); list `light_spill` before `interior_silhouettes`/`indicator_leds` so props are drawn on top. SCENE_AUTHORING §14 golden call updated to NORMAL blend + `ramp="spill"`.

### D-022 · 2026-09-16 · Vignette bands snap to exact palette colors
Why: multiplying flat hull colors by 0.7–0.93 moved them off the palette grid and re-enabled dither on the whole outer frame. Darkened bands now take the nearest palette color (no dither); the untouched centre keeps float values so gradients still dither. Zero strength is an identity.
Consequence: on some palettes a darkened hull entry snaps to a near-black of a different ramp (e.g. `void[2]`), giving a faint hue shift in the corners; add a darker hull entry to the palette if that shows.

### D-023 · 2026-09-17 · V8 motion bands and V12 focal threshold calibrated from the golden scene (method in scripts/calibrate_checks.py)
Why: §18 M2 requires calibrated thresholds. Method: the V8 statistic (mean abs luminance change over 64 evenly spaced consecutive frame pairs) was measured on the accepted golden scene (focus) and on two variants sharing its palette/aperture — a sleep-like one (no satellite, twinkle 2, breathing LEDs, no city lights) and a relax-like one (drifting dust particles, faster twinkle, 3 satellite passes, 12 LEDs). Measured: sleep 8.6e-5, focus 1.6e-4, relax 8.5e-4. Band ceiling = 3× the reference (generous: V8 guards against obviously busy scenes, not taste); floor = 1e-6 for every purpose so a frozen scene fails. V12 threshold = 0.5 × the golden max 8×8 block luminance std at 320×180 (0.398 → 0.20), warning-only.
Consequence: `[checks] motion_band = { sleep = [1e-6, 0.00026], focus = [1e-6, 0.00049], relax = [1e-6, 0.00254] }`, `focal_min_contrast = 0.20`; re-run `uv run python scripts/calibrate_checks.py` after any change to the golden scene and record the new numbers here.

### D-024 · 2026-09-17 · Golden scene accepted at critic round 4 (overall 8, min score 7); minor hints deferred
Why: the render-critic (fresh session each round) scored rounds G1 6 → G2 7 → G3 7 → G4 8/pass. The five remaining minor hints (city clusters even tighter, planet_day[0] slightly darker vs planet_night[2], stronger console rim/spill, seat headrest step, fewer plus-stars) were not applied so the stored goldens equal the judged render. Alternative rejected: applying them un-critiqued.
Consequence: goldens in tests/golden/orbital_observatory are the G4 render; any change to the scene or an effect it uses requires `--update-golden` with the visual change stated in the commit and, for the golden scene, a new critic pass.

### D-025 · 2026-09-19 · Audio engine: exact block-size invariance, streaming calibration, procedural built-in assets
Why: determinism (I3) for stateful generators is only provable if output does not depend on how the stream is cut. Every source/filter/modulator/track/master stage is byte-identical at 10 s / 7 s / 1.3 s blocks (int64 fixed-point oscillator phase, integer in-cycle LFO counters, events and grains scheduled by absolute sample index with carried tails, limiter as sliding-min + integer box average). Calibration measures 15 min through the master chain with a constant-memory BS.1770 meter (pyloudnorm on a concatenated array would need ≈ 1.4 GB). Ten procedural assets (`proc:*`, fixed seed, CC0, approved) ship in code so every soundscape has bed/body/detail without network; the golden audio uses only those (no FREESOUND_API_KEY on this machine).
Consequence: the master chain adds 252 samples of latency (5 ms leading silence); FLAC is written at compression level 0.35 (≈ 580 MB/h); Freesound fetch is covered by a fake HTTP client + fixtures only — the real API is `external`/untested.

### D-026 · 2026-09-19 · Audio QC interpretations: A0 build check, A9 advisory, pending assets warn until final
Why: §8.5 leaves details open. `reports/audio_qc.json` has A0 (build) + A1–A10; a build failure marks A1–A10 `skipped`. A9 (event density) never fails: events are mandated 6–18 dB under the bed, so onsets on the mixed envelope are not countable (0 detected for the golden 0.6/min clicks); it reports a warning or `did_not_run`. A10 fails on any non-CC0 asset always, and on `pending` assets only with `final=True` (final render); during AUDIO_QC pending is a warning surfaced at the human gate. Harshness is the mean over sampled windows (max in details); loudness-jump rises are measured only from windows above −70 LUFS.
Consequence: event-rate discipline is enforced by the declared parameters (SCENE_AUTHORING §7.2) and the critic/human gate rather than by measurement.

### D-027 · 2026-09-19 · LLM bridge: prompt on stdin, `--tools ""` for tool-less roles, stdout/stderr to temp files, per-attempt timeout
Why: verified with the installed CLI (2.1.273; one real call): print mode reads the prompt from stdin, which keeps prompts out of `ps` and avoids argv limits; an empty `--allowedTools` only means "nothing pre-approved", so roles without tools use `--tools ""`. Child stdout/stderr go to temporary files rather than pipes so a surviving grandchild can never block the bridge after a process-group kill. The single contract retry (`--resume` with the validation error) gets its own timeout budget. Quota wordings live in one table (`QUOTA_PATTERNS`), reset hints ("resets 9:50pm", "|<unix ts>") become `retry_after_s`.
Consequence: worst-case call time is 2× `timeout_s`; `LLMTimeout` / `LLMProcessError` are defined in `llm/bridge.py`; every attempt is logged to `jobs/<id>/llm/<seq>_<role>.json` without environment data.

### D-028 · 2026-09-19 · Role tools: spec_writer gets Write/Edit; Bash rules use the `prefix:*` form; pytest pattern is inert
Why: §10.2 gave spec_writer only Read + Bash, but it must create `spec.json` and iterate on `lw spec validate`. Bash permissions use `Bash(lw preview:*)`-style prefix rules (matches the bare command or prefix + args). `Bash(python -m pytest jobs/*)` is kept from §10.2 but cannot match with `cwd=jobs/<id>/`; the authoring workflow never needs it. Until M5, spec_writer is told the supplied neighbours list replaces `lw registry similar`.
Consequence: sandbox verification also runs after SPEC; §10.2 updated; the SceneSpec example inside the spec_writer prompt is a different (lighthouse) scene marked FORMAT ONLY so the model does not clone the golden concept.

### D-029 · 2026-09-19 · Pipeline runner semantics: atomic state+flags commit, stage-level resume, budgets reset on human resume
Why: §11.1 demands idempotent, resumable stages. State change, flag updates (counters, critique round) and the state event are one SQLite transaction; a job found in a working state re-runs that stage from its beginning, and stages reuse finished outputs (valid spec.json, authored scene, critique_<r>.json, metadata.json) so a crash between work and transition never costs a second LLM call. CANCELLED/FAILED/WAITING_QUOTA resume from `flags.cancelled_in / failed_in / quota.stage`; a human resume of a FAILED job resets the CHECK and audio-QC failure budgets. `run_job` does not wait for `quota.retry_at` — the scheduler/UI worker gates on `quota_due(job)`; backoff doubles 30 min → 5 h cap, a CLI reset hint wins (clamped 60 s–5 h). One runner per job (in-process set + `flags.runner_pid` liveness); `lw stop` sets `flags.stop_requested`, polled every 0.5 s.
Consequence: known gap — a crash after a reviser finished inside CRITIQUE but before the transition repeats that reviser call once.

### D-030 · 2026-09-19 · `revise` re-enters AUTHOR with the human note; approval does not block on pending assets
Why: `revise_job` stores `flags.revise_note`, resets budgets (`critique_cycle_start`) and moves the job to AUTHOR, where `scene_reviser` runs with the note and the normal CHECK → CRITIQUE → AUDIO path follows; the UI and CLI share that function. Pending CC0 assets are listed in the review summary but only the final render gates on them (A10 with `final=True`), so a human can approve the look/sound first.
Consequence: METADATA is reused after a revision; a revision costs one reviser call plus the critique loop.

### D-031 · 2026-09-19 · Sandbox verification quarantines instead of deleting, and also runs after SPEC
Why: anything an LLM call changes outside `jobs/<id>/` and `assets/audio/` is a violation (I7), but a concurrent human edit must never be destroyed: offending content is copied to `jobs/<id>/reports/sandbox_quarantine/` before tracked files are restored (to their pre-call content when they were already dirty) and new files removed. Git mode (`git status --porcelain -uall` before/after) is used only at the repository top level; elsewhere a content-hash walk is used (cannot restore modifications → `unrestorable`). V14 is `violation` (job FAILED) at the moment of the violation and `violation_restored` (warning) on resume when everything was restored.
Consequence: do not edit the checkout while a real run is in progress — run real acceptance from a separate worktree (as done for M4).

### D-032 · 2026-09-19 · Dedup works without downloads: a field-weighted hashing embedder with its own thresholds
Why: §13 assumed sentence-transformers, but that pulls torch (hundreds of MB) onto a machine with 59 GB free, and DEDUP must never be the reason a job cannot run. `hashing-v1` hashes word uni/bigrams and char 3–5-grams into one block per canonical `dedup_text` field, so cosine is a weighted mean of per-field similarities (viewpoint and setting dominate, exactly the §3.4 distinctness axes). Its thresholds are calibrated separately (0.92 reject / 0.70 review) against a labelled fixture set rather than reusing MiniLM's 0.85/0.75. The embedder name is stored per vector; vectors from another embedder are re-encoded lazily.
Consequence: `uv sync --extra dedup` (CPU-only torch index) switches to MiniLM and its config thresholds; the MiniLM path is untested here (`external`). Free-text queries (`lw registry similar "<prose>"`, spec_writer neighbours) are ranked in a flat bag-of-features space because prose has no fields.

### D-033 · 2026-09-19 · Registry status is mirrored from the pipeline and the human gate
Why: a concept must stop blocking others as soon as its job is rejected, and must be recorded once approved. `runner._commit` marks `rejected` on any transition to REJECTED; `review.approve_job` / `reject_job` mark `approved` / `rejected`; M6 will mark `scheduled`/`published` with the video id. Bookkeeping failures are logged, never raised, so they cannot break a transition. A safety net joins job state, so a `candidate` of a REJECTED job is ignored anyway.
Consequence: the DEDUP stage no longer silently passes when the registry cannot be imported — that is now a real failure.

### D-034 · 2026-09-20 · Packaging runs as the tail of RENDERING; PACKAGED stays a waiting state
Why: §11.1 makes PACKAGED a state the human acts on (`states.WORKING` excludes it), so the runner can never dispatch a stage function keyed to it — but the thumbnail and the metadata lint must happen without a human in between. `stages/package.py` keeps that work (and its `Outcome(PACKAGED)`) separate and testable; `stages/render.py` calls it after the mux and returns its outcome. Only RENDERING and UPLOADING are registered in `STAGES`/`CLEANUPS`.
Consequence: a failing metadata lint fails the *RENDERING* stage (`flags.failed_in=RENDERING`); re-running `lw render` after fixing `spec.json` reuses the cached loop and audio, so a repackage costs seconds, not hours.

### D-035 · 2026-09-20 · The expensive render products are cached by input digest, `final.mp4` never is
Why: RENDERING must be idempotent and resumable (§11.1) without re-encoding 1440 frames or re-rendering 8 h of audio after an unrelated failure. `render/loop.json` and `render/audio.json` record the scene-code digest, the spec digest, the encoder settings (loop) and the duration (audio); they are written only after a complete render, so a truncated product can never be mistaken for a finished one. `final.mp4` is always re-muxed (cheap, and the requested duration may have changed) and is deleted by `CLEANUPS[RENDERING]` together with every `*.part` on a cancel.
Consequence: editing `scene/scene.py` or `spec.json` invalidates the loop clip automatically; the audio is rendered to `render/audio.part.flac` and renamed, because `render_audio` streams into its output file and a cancel would otherwise leave a truncated FLAC.

### D-036 · 2026-09-20 · YouTube goes through a plain-HTTP client; only the consent flow needs google libs
Why: the upload is one resumable PUT loop and one token refresh — `google-api-python-client` would add three dependencies to the runtime path for that, and its transport is hard to fake. `publish/youtube.py` speaks the documented protocol over the injectable `HttpLike` transport (the same shape as the Freesound client), so the fake in `tests/fakes/fake_youtube.py` keeps real state instead of mocking calls. `google-auth-oauthlib` is imported lazily inside `authorize()`; missing → `CredentialInvalid` with `uv sync --extra youtube`. Scope requested: `youtube.upload` only (`thumbnails.set` accepts it).
Consequence: token refresh, backoff, 429/403 classification and quota accounting are ours to own and to test. `LW_YOUTUBE_TOKEN` / `LW_YOUTUBE_CLIENT_SECRET` override the `~/.config/loopwright/` paths so tests never touch the real home directory. If `thumbnails.set` turns out to need a broader scope on the real account, widen `SCOPES` and re-authorize.

### D-037 · 2026-09-20 · A lost upload response is recovered from the session, never by re-uploading
Why: "the bytes arrived but the answer did not" is the one failure that can publish a duplicate video, and with the `youtube.upload` scope alone we cannot list the channel to check. The resumable session URI is persisted in `publish/upload_session.json` before the first byte; on resume the stage asks the session for its status (free, no quota): `200/201` returns the video resource that was lost, `308` resumes from the last confirmed byte, and the quota is charged only when a session is created.
Consequence: if the session itself is gone (404/410) the stage FAILS with instructions instead of retrying — the human checks studio.youtube.com and deletes `publish/upload_session.json` to start a fresh (1600-unit) upload. `publish/upload.json` is the idempotency marker: when it exists, the stage skips straight to the thumbnail and the bookkeeping.

### D-038 · 2026-09-20 · Render duration and encoder settings have flag/env overrides
Why: `lw render --hours` only offers 1/3/8/10 (D-003), but tests and scene debugging need a one-minute final render, and a milestone test cannot spend 15 minutes in `-preset slow`. `flags.render_seconds` / `LW_RENDER_SECONDS` override the duration in seconds and `flags.render_preset` / `render_crf` (env `LW_RENDER_PRESET` / `LW_RENDER_CRF`) override the x264 settings; all default to the §7.8 values.
Consequence: the metadata lint still checks the title against `render_hours` (not the seconds override), so a debug render keeps the production title rules. The overrides are per job in SQLite, so they survive a resume and are visible in `lw status --json`.

### D-034 · 2026-09-20 · UI primary-button precedence, deep links, and a mirrored state table in JS
Why: §21.2 says Start becomes Revise with a preview and Resume for CANCELLED/FAILED, but leaves the overlap open. Precedence: queued → "Queued" (disabled); working → "Running…" (disabled); CANCELLED/FAILED/WAITING_QUOTA → **Resume**; else a preview exists → **Revise** (the prompt text is the note); else **Start**. A resumable job that also has a preview gets a secondary Revise so neither action is lost. The selected job lives in the URL fragment (`/#<job-id>`) so a reload returns to the same scene; drawer state is a `localStorage` convenience wrapped in try/catch.
Consequence: `ui/static/components/states.js` mirrors `pipeline/states.py` (MAIN_LINE, TERMINAL, RESUMABLE, WORKING) and must be updated in the same commit whenever §11.1 changes; a static test asserts the JS event-kind set equals §21.3's.

### D-035 · 2026-09-20 · `review_summary` carries full check tables and the layers plan
Why: §21.2 wants check.json and audio_qc.json rendered as pass/fail tables with the pending-asset list; the summary previously exposed only `{passed, summary}` for the visual checks, so the UI could not draw the table. Both tables now expose `{id, name, passed, warning, value, threshold, fix_hint}` per row, plus `layers_plan` from the spec.
Consequence: `lw review` and the UI Details drawer read exactly the same dict; adding a check id automatically appears in both.

### D-036 · 2026-09-20 · Another job's workspace is "foreign", not a sandbox violation
Why: jobs run concurrently. The UI worker writes `jobs/<other>/input.json` the instant a second job is created, and a human can do the same from a second terminal, while this job's `claude` call is in flight. The strict rule (anything outside `jobs/<id>/` and `assets/audio/` is a violation) therefore FAILED the running job on completely ordinary use — found by the M8 backend tests. Changes under another job's directory are now collected as `foreign` in the sandbox result and surfaced as a V14 **warning**; the engine, tests, docs, prompts, examples and `.claude/` remain hard violations, which is what I7 exists to protect. A foreign change never masks a real one in the same call (regression test).
Consequence: a runtime model that wrote into a sibling job's workspace would be reported but not stopped. That is accepted: it cannot touch the engine, the sibling's own CHECK would still fail on bad code, and the alternative breaks concurrent operation entirely.

### D-037 · 2026-09-20 · The critic gets 20 turns, the metadata writer 10 (§10.2 said 6 and 4)
Why: a real acceptance run FAILED at CRITIQUE with `error_max_turns` — "Reached maximum number of turns (6)". The critic must open up to eleven images (contact, motion, seam and eight keyframes) plus `spec.json`, and every `Read` costs a turn, so 6 leaves nothing for the judgement itself. The first round happened to fit; the second did not, which is exactly the kind of fragility that turns into a failed job overnight. The metadata writer reads the contact sheet and the spec for the same reason.
Consequence: a critic call costs more of the subscription; the 900 s short timeout still applies. `error_max_turns` remains a stage failure (the model produced no verdict), and a FAILED job resumes into CRITIQUE with `lw run`.

### D-038 · 2026-09-20 · Tests can never see the human's real credential files
Why: a test wrote a **fake** YouTube token into `~/.config/loopwright/youtube_token.json` on this machine. `lw upload` and the UI's `/api/capabilities` both key off that file's existence, so the Upload button appeared and an upload would have failed against a made-up refresh token. An autouse fixture in `tests/conftest.py` now points `LW_YOUTUBE_TOKEN` and `LW_YOUTUBE_CLIENT_SECRET` at a per-test tmp directory and clears `FREESOUND_API_KEY`, so no test can read or write the real paths.
Consequence: a test that wants credentials must set those variables itself; `lw ui` reports `youtube: false` again on a machine without real credentials. The stray file was moved to the session scratchpad, not deleted blindly.

### D-039 · 2026-09-20 · Packaging rewrites the duration in the title to the hours actually rendered
Why: found in the M8 manual acceptance. `spec.duration_hours` is what the concept was planned for (8 h here); Save video and `lw render --hours` may render something else, and the metadata lint's M2 rightly demands that the title state the file's real duration. So "Save video → 1 h", a flow §21.2 documents, failed every job whose spec said 8 hours. The duration phrase is the one mismatch that can be reconciled mechanically, so packaging rewrites it ("8 Hours" → "1 Hour", pluralised) and re-writes `spec.json`; a title with no duration phrase is untouched and M2 still fails it.
Consequence: the title of a short test render says the short duration, which is what that file actually is. Re-rendering at the spec length rewrites it back.

### D-040 · 2026-09-21 · `lw ui` claims the port before it announces the URL
Why: on this machine a neighbouring project (`pw`, Pixelwright) already served 127.0.0.1:8765, our documented default. `lw ui` printed "Loopwright UI on http://127.0.0.1:8765" and only then died with a raw uvicorn errno, so the human was told to open a URL that belongs to a different application. The command now probes the port first and refuses with the holder's process name and a ready-made `--port` suggestion; a lost race between probe and bind is caught too.
Consequence: the default port stays 8765 (§15), because the collision is local to this machine, not a property of the tool.

### D-041 · 2026-09-21 · Running out of turns is recoverable when the work is on disk
Why: a live run FAILED at SPEC with `error_max_turns` although `spec.json` was written and valid — the role had done the job and only lost its closing JSON block. The same thing had already cost a run at CRITIQUE (D-037). The closing block is how the model *reports*; the file is the actual work. The bridge now raises a distinct `LLMTurnsExhausted`, SPEC accepts a valid `spec.json` written before the cutoff, and AUTHOR accepts a `scene.py` and hands it to CHECK, which is the stage whose job is to judge code. Both record an `llm` event with `status="turns_exhausted"` so nothing is hidden. With no artefact on disk the stage still fails.
Consequence: `spec_writer` also gets 30 turns instead of §10.2's 12 (it queries the effect catalogue, writes a file and iterates on `lw spec validate`). Roles whose only product *is* the JSON block (critic, dedup_judge, metadata_writer, ideator) are unaffected — for them a lost block really is a failure.

### D-042 · 2026-09-21 · sentence-transformers installed and made the default it always was; the hashing fallback cannot judge meaning
Why: the live acceptance runs exposed the fallback's real limit. `hashing-v1` similarity is **bimodal**: near-verbatim restatements score > 0.92 and anything reworded drops below 0.70, so the review band is almost empty and `dedup_judge` practically never fires. Measured on two real model-written specs that are the *same concept in different words* (a timber hut window on a rainy mountain night): hashing scored **0.597** and would have published the duplicate; MiniLM scores **0.930** and rejects it. `uv sync --extra dedup` (CPU-only torch index, ~5 GB installed) is now done on this machine, and DEDUP rejected the duplicate for real. Against MiniLM five of the six ideator concepts land inside 0.75–0.85, i.e. the judge's band is genuinely populated.
Consequence: `LW_DEDUP_MODEL` overrides `[dedup] model`, and the registry tests pin themselves to `hashing` because their thresholds were calibrated for it — otherwise the suite would pass or fail depending on whether the optional extra happened to be installed. The MiniLM path has its own tests that skip when it is absent. Without the extra, Loopwright still runs and still catches literal duplicates; it just cannot catch reworded ones.
