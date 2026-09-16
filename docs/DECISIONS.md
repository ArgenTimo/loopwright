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
