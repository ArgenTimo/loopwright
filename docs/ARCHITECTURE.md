# Loopwright — Technical Architecture & Build Specification

> **Audience:** the LLM agent that BUILDS Loopwright (engine, pipeline, CLI, tests).
> **Companion doc:** `docs/SCENE_AUTHORING.md` — read by the LLM that AUTHORS scenes at runtime. The engine API in §7 and §8 of this document is the contract that doc depends on. If you change the API, update both documents in the same commit.
>
> **Normative language:** MUST / MUST NOT = hard requirement. SHOULD = default, deviate only with a written reason in `docs/DECISIONS.md`. MAY = optional.
>
> **Conflict resolution order:** Core invariants (§6) > Hard constraints (§2) > everything else. If a requirement is ambiguous AND blocks progress, stop and ask the human; otherwise pick the simplest option, record it in `docs/DECISIONS.md`, and continue.

---

## 1. Product summary

Loopwright turns a short text prompt (e.g. *"night shift in an orbital observatory, for focus"*) into a finished, upload-ready **long-form (3–10 h) seamlessly looping pixel-art ambience video with a non-repeating soundscape**, and schedules it on YouTube.

Key idea: **video is produced by code, not by generative video models.** An LLM (Claude Opus, invoked through Claude Code headless mode) composes each scene from a reusable, tested effect library and writes small amounts of scene-specific code. Audio is procedural synthesis plus CC0 field recordings, rendered for the full duration so it never audibly loops.

Target cadence: one video every 1–3 days, with ~5–15 minutes of human attention per video (an approval gate).

### 1.1 Why the architecture looks like this
- LLMs write plausible code in one shot but **cannot see their render or hear their audio**. Quality therefore comes from: (a) a strong, pre-tested effect library, (b) hard automatic checks, (c) a visual critique loop on rendered keyframes, (d) a human listening gate.
- Code-generated visuals give **mathematically seamless loops**, zero GPU cost, determinism, and an auditable authorship trail.
- Every job is fully described by `spec.json` + `scene/*.py` + seed → any video can be re-rendered bit-identically. The repository is the archive; rendered files are disposable.

---

## 2. Hard constraints

| # | Constraint |
|---|---|
| H1 | **LLM access ONLY via Claude Code CLI headless mode (`claude -p`)** using the human's subscription. The app MUST NOT call the Anthropic HTTP API directly and MUST NOT require an API key. |
| H2 | The LLM subprocess environment MUST NOT contain `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` (their presence can silently switch billing to per-token API rates). Strip them and log a warning if found in the parent env. |
| H3 | Zero paid third-party services. Allowed external services: YouTube Data API v3 (free quota), Freesound API (free key), PyPI/Hugging Face downloads. |
| H4 | Rendering MUST run on CPU only (8 cores assumed). GPU MAY be used opportunistically but never required. |
| H5 | All audio assets MUST be CC0. License + source URL + author MUST be stored in the asset manifest. No generated music in v1. |
| H6 | Output: 3840×2160 (4K UHD), H.264 in MP4, AAC 256 kbps 48 kHz stereo, duration ≤ 12 h. |
| H7 | Language: Python 3.12. Everything is deterministic given `(spec, scene code, seed, engine version)`. |
| H8 | No IP-derived content (franchises, brands, logos, real people). Enforced at spec stage and in metadata lint. |

---

## 3. Glossary

| Term | Meaning |
|---|---|
| **Job** | One video from prompt to upload. Has a workspace directory and a state. |
| **SceneSpec** | Validated JSON describing the scene (§9). Human-readable plan; code is the source of truth for visuals. |
| **Scene code** | `jobs/<id>/scene/scene.py` (+ `audio.py`, optional `effects_local.py`) written by the scene author LLM. |
| **Base resolution** | Internal pixel grid, 480×270 (default) or 320×180. Upscaled by integer factor with nearest-neighbor. |
| **N** | Frames in one loop = `fps × loop_seconds`. |
| **Phase (φ)** | Normalized time in `[0, 1)`: `φ = (frame mod N) / N`. |
| **Integer cycles (k)** | Every periodic motion completes an integer number of cycles per loop. This is what makes loops seamless. |
| **Layer** | Object that draws one RGBA image per frame. Belongs to a **Stack**. |
| **Stack** | Ordered compositing group: `EXTERIOR_FAR`, `EXTERIOR_MID`, `EXTERIOR_NEAR`, `GLASS`, `INTERIOR`, `POST`. |
| **Aperture** | The window/porthole through which the exterior is seen. Exterior + glass stacks are clipped to it. |
| **Ramp** | Named ordered list of 3–7 palette colors (dark → light) used for shading. |
| **Effect** | Registered, parameterized, tested Layer or PostEffect class in the library. |
| **Bed / Texture / Event / Rhythm** | Audio track kinds (§8). |
| **Critic** | Separate LLM session that scores rendered keyframes against a rubric. |

---

## 4. System overview

```
 prompt ──► SPEC ──► DEDUP ──► AUTHOR ──► CHECK ──► CRITIQUE ──┐
             │         │          ▲         │          │        │ pass
             │         │          └─────────┴──────────┘ revise │ (≤3 rounds)
             │         ▼ duplicate                               ▼
             │      REJECTED                         AUDIO ──► AUDIO_QC ──► METADATA
             │                                         ▲          │ fail (≤2)     │
             │                                         └──────────┘               ▼
             │                                                        AWAITING_APPROVAL (human)
             │                                                                    │ approve
             ▼                                                                    ▼
          FAILED ◄──── any unrecoverable error ────  RENDERING ──► PACKAGED ──► UPLOADING ──► SCHEDULED
                                    WAITING_QUOTA (usage limit hit; auto-resume with backoff)
```

Components:
1. **Engine** (`loopwright.engine`) — time model, layers, compositing, palette quantization, periodic primitives, sprites, parallel frame rendering.
2. **Effects library** (`loopwright.effects`) — registered, tested effects with pydantic param schemas.
3. **Audio engine** (`loopwright.audio`) — streaming generators, asset pool, mixer, mastering, QC.
4. **Checks** (`loopwright.checks`) — deterministic validators with JSON reports.
5. **LLM bridge** (`loopwright.llm`) — `claude -p` wrapper, roles, prompt templates, output contracts.
6. **Pipeline** (`loopwright.pipeline`) — state machine, job workspace, persistence (SQLite).
7. **Registry** (`loopwright.registry`) — semantic dedup of concepts.
8. **Publish** (`loopwright.publish`) — final encode, thumbnail, metadata lint, YouTube upload.
9. **CLI** (`lw`) — typer-based interface to all of the above.

---

## 5. Repository layout

```
loopwright/
├── CLAUDE.md                       # builder instructions (harness)
├── pyproject.toml
├── loopwright.toml                 # runtime config (§16)
├── .claude/                        # harness: settings, hooks, skills, agents
├── docs/
│   ├── ARCHITECTURE.md             # this file
│   ├── SCENE_AUTHORING.md          # runtime LLM instructions
│   ├── EFFECTS.md                  # AUTO-GENERATED from registry; never edit by hand
│   ├── DECISIONS.md                # build-time decision log
│   └── PROGRESS.md                 # living milestone checklist
├── prompts/                        # jinja2 templates per LLM role
│   ├── spec_writer.md.j2
│   ├── scene_author.md.j2
│   ├── scene_reviser.md.j2
│   ├── critic.md.j2
│   ├── dedup_judge.md.j2
│   ├── metadata_writer.md.j2
│   └── ideator.md.j2
├── src/loopwright/
│   ├── engine/      {ctx.py, layer.py, stacks.py, compositor.py, palette.py, periodic.py, sprite.py, render.py, export.py}
│   ├── effects/     {__init__.py (registry), sky.py, stars.py, celestial.py, silhouette.py, lights.py,
│   │                 particles.py, rain.py, glass.py, fog.py, water.py, caustics.py, shafts.py,
│   │                 movers.py, aperture.py, interior.py, post.py}
│   ├── audio/       {ctx.py, sources.py, filters.py, tracks.py, mix.py, assets.py, master.py, qc.py}
│   ├── checks/      {visual.py, audio.py, spec.py, metadata.py, report.py}
│   ├── llm/         {bridge.py, roles.py, contracts.py}
│   ├── pipeline/    {states.py, jobs.py, db.py, stages/*.py}
│   ├── registry/    {embed.py, store.py, judge.py}
│   ├── publish/     {thumbnail.py, metadata.py, youtube.py}
│   ├── schema/      {spec.py, reports.py}
│   └── cli.py
├── assets/
│   ├── audio/<asset_id>.flac
│   ├── audio/manifest.jsonl
│   └── sprites/*.txt               # shared ASCII sprites
├── examples/
│   └── orbital_observatory/        # GOLDEN SCENE (built in M2, see §18)
├── jobs/                           # per-job workspaces (gitignored except spec + scene + reports)
│   └── CLAUDE.md                   # redirects runtime roles to SCENE_AUTHORING.md
├── data/loopwright.db              # SQLite: jobs, events, registry
└── tests/
```

---

## 6. Core invariants

These are the non-negotiable properties of the system. Tests MUST enforce each.

- **I1 — Frame purity.** `Layer.draw(fc)` is a pure function of `fc` (and state built in `setup`). No state may carry over between `draw` calls. Consequence: frames can be rendered in any order, in parallel.
- **I2 — Loop closure.** Every time-varying quantity is a function of phase `φ` with **integer cycles per loop**. Evaluating any layer at `φ = 0` and at `φ = 1.0` MUST produce identical output (tolerance: identical after palette quantization).
- **I3 — Determinism.** All randomness derives from `SceneCtx.rng(name)` / `AudioCtx.rng(name)`, which are seeded from `(spec.seed, name)`. Same inputs → byte-identical frames and audio samples across processes and runs. `random`, `np.random.*` global state, `time`, and `hash()` of strings MUST NOT be used in engine or scene code.
- **I4 — Pixel integrity.** Geometry is placed on integer base-pixel coordinates. No anti-aliasing, no gaussian blur, no subpixel sampling in the base buffer. Upscaling is exclusively nearest-neighbor by an integer factor.
- **I5 — Palette lock.** Every final frame is quantized to the spec palette (≤ 32 colors) using a **fixed, screen-space** ordered dither. Temporal/random/error-diffusion dithering MUST NOT be used (causes flicker).
- **I6 — Audio non-repetition.** Audio is NOT looped at the video period. It is rendered stochastically for the full duration. No source recording may play back an identical segment twice within 5 minutes.
- **I7 — Sandboxed authorship.** LLM-authored code lives only under `jobs/<id>/`. The engine and library are read-only to runtime LLMs; the pipeline verifies this after each LLM call (§10.3).
- **I8 — Reproducibility record.** Every job stores engine version (git SHA and `loopwright.ENGINE_API_VERSION`), spec, scene code, seed, and all reports. Re-render MUST be possible from these alone.

---

## 7. Rendering engine

### 7.1 Coordinates & buffers
- Origin top-left, x right, y down, units = base pixels.
- Layer output: `np.ndarray[float32]` shape `(H, W, 4)`, straight (non-premultiplied) RGBA in `[0, 1]`. Color values are sRGB-encoded (no linearization in v1 — keeps palette math intuitive).
- Post effects operate on composited RGB `(H, W, 3)`.
- A 480×270 RGBA float32 frame is ~5 MB; keep per-layer allocations reused inside `draw` via preallocated buffers created in `setup` (allowed: they are overwritten fully each call, so purity holds).

### 7.2 Time model

```python
@dataclass(frozen=True)
class FrameCtx:
    frame: int        # 0..N-1
    n: int            # N
    fps: int
    phase: float      # frame / n, in [0,1)
    w: int
    h: int
```
- `FrameCtx` MUST NOT expose unreduced time. The test harness may build `FrameCtx` with `phase=1.0` via `FrameCtx._closure_probe(n, ...)` to verify I2.
- Constraints validated at spec load: `fps ∈ {8, 12, 24}` (default 12); `loop_seconds ∈ [60, 240]`, even; GOP length `2·fps` divides `N`.

```python
@dataclass(frozen=True)
class SceneCtx:
    w: int; h: int; fps: int; n: int
    seed: int
    palette: Palette
    aperture: ApertureMask      # boolean mask (H,W) + geometry
    sprites: SpriteBank
    def rng(self, name: str) -> np.random.Generator: ...   # PCG64(SeedSequence([seed, stable_hash(name)]))
```
`stable_hash` MUST be a fixed algorithm (e.g. first 8 bytes of blake2b) — never Python `hash()`.

### 7.3 Layers, stacks, aperture, compositing

```python
class Stack(IntEnum):
    EXTERIOR_FAR = 0; EXTERIOR_MID = 1; EXTERIOR_NEAR = 2; GLASS = 3; INTERIOR = 4; POST = 5

class Blend(StrEnum):
    NORMAL = "normal"; ADD = "add"; SCREEN = "screen"; MULTIPLY = "multiply"; LIGHTEN = "lighten"

class Layer(ABC):
    name: str
    stack: Stack
    blend: Blend = Blend.NORMAL
    opacity: float = 1.0
    def setup(self, sc: SceneCtx) -> None: ...          # static precompute; may use sc.rng(self.name)
    @abstractmethod
    def draw(self, fc: FrameCtx) -> np.ndarray: ...     # (H,W,4) float32, pure in fc

class PostEffect(ABC):
    name: str
    stack: Literal[Stack.POST] = Stack.POST
    def setup(self, sc: SceneCtx) -> None: ...
    @abstractmethod
    def apply(self, fc: FrameCtx, rgb: np.ndarray) -> np.ndarray: ...
```

Compositing order per frame:
1. Start with opaque black `(H,W,3)`.
2. Layers sorted by `(stack, index in build() list)`.
3. `EXTERIOR_*` and `GLASS` layers are multiplied by the aperture mask before blending. If `aperture.shape == "none"` the mask is all-ones.
4. `INTERIOR` layers unclipped.
5. `POST` effects applied in list order.
6. **Final quantization** (automatic, not authorable) → `(H,W,3) uint8` palette colors.

Scene entrypoint contract (in `jobs/<id>/scene/scene.py`):
```python
def build(spec: SceneSpec, sc: SceneCtx) -> list[Layer | PostEffect]: ...
```

### 7.4 Palette & quantization
- `Palette.from_spec(spec.palette)`: validates hex colors, ramps of 3–7 colors, ≤ 32 unique colors total.
- API: `pal.ramp(name) -> np.ndarray (k,3)`, `pal.color(ramp, i) -> np.ndarray (3,)`, `pal.shade(ramp, t: float|array) -> colors` (t in [0,1] mapped to nearest ramp index — never interpolated between entries).
- Quantizer: precompute a 32³ (or 64³) LUT from RGB → palette index using nearest color in a perceptual space (OKLab). Apply fixed 4×4 Bayer threshold offsets in screen space scaled by `dither_strength ∈ [0, 1]` (spec-level, default 0.35). Output uint8 RGB.
- Quantization MUST be vectorized; budget ≤ 5 ms/frame at 480×270.

### 7.5 Periodic primitives (`loopwright.engine.periodic`, imported as `P`)

All helpers MUST satisfy I2 by construction and validate integer-cycle arguments (raise `LoopClosureError` on non-integers).

```python
P.osc(phase, k: int, offset=0.0) -> float|ndarray            # sin(2π(kφ + offset)), k integer
P.tri(phase, k: int, offset=0.0) -> ...                       # triangle wave in [-1,1]
P.saw(phase, k: int, offset=0.0) -> ...                       # sawtooth in [0,1)
P.scroll(phase, period_px: int, cycles: int) -> int           # integer pixel offset in [0, period_px)
P.step(value: float, quantum: int = 1) -> int                 # floor to integer pixels (monotonic-safe)
P.smooth_loop_noise(phase, seed_key: str, harmonics: int = 6, rolloff: float = 1.5) -> float
      # sum of sin with integer harmonics 1..H, random amps/phases from rng(seed_key); normalized to [-1,1]
P.loop_noise_field(sc, key: str, grid=(68,120), t_slices=48, octaves=3) -> NoiseField
      # precomputed spatio-temporal noise, periodic in time (FFT spectral synthesis on a (T,h,w) volume
      # with wrap-around in all axes); NoiseField.sample(fc, scale, offset_px) -> (H,W) float32 via
      # bilinear space / linear wrap-time interpolation
P.schedule(sc, key: str, count: int, duration_frames: int, min_gap_frames: int) -> Schedule
      # deterministic event windows inside one loop; Schedule.active(fc) -> list[(event_idx, local_t in [0,1])]
P.divisors(n) -> list[int]                                    # helper for lifetimes that must divide N
```

Rule for particle-like motion: position `p(φ) = p0 + v·(kφ) mod extent` with integer `k` and wrapping extent, OR lifetime `L_frames` dividing `N` with staggered deterministic offsets.

### 7.6 Sprites
- Text format (`assets/sprites/*.txt` or inline strings):
```
# key: . = transparent ; a = hull:1 ; b = hull:3 ; c = led:4
..aaaa..
.abbbba.
aabccbaa
```
- `Sprite.from_ascii(text, key: dict[str, None | tuple[ramp, index]], palette)`.
- `SpriteBank` loads shared sprites by name; scene code may register inline sprites in `setup`.
- Blit: `blit(buf, sprite, x: int, y: int, flip_x=False)` — integer coordinates only.

### 7.7 Effect registry & library v1

Registration:
```python
@register_effect(
    name="starfield",
    stacks={Stack.EXTERIOR_FAR, Stack.EXTERIOR_MID},
    tags={"space", "night", "sky"},
    cost_ms=4,                     # measured by benchmark test, auto-updated
    summary="Static star points with periodic twinkle.",
)
class Starfield(Layer):
    class Params(EffectParams):    # pydantic; IntCycles / DivisorFrames / RampName typed fields
        density: confloat(gt=0, le=0.05) = 0.003
        twinkle_cycles: IntCycles = 4
        ramp: RampName = "star"
        ...
```
- `get_effect(name)` returns a factory: `get_effect("starfield")(name="stars", stack=Stack.EXTERIOR_FAR, **params)`; unknown params → validation error listing valid params.
- Special field types: `IntCycles` (int ≥ 0), `DivisorFrames` (validated against N at setup), `RampName` (validated against palette), `BBox` (int tuple, within frame), `SpriteRef`.
- `lw effects list --json` MUST emit name, summary, stacks, tags, cost_ms, full JSON schema of Params (with descriptions and defaults).
- `docs/EFFECTS.md` MUST be generated from the registry (`lw effects doc`) and regenerated in CI.

Library v1 (MUST implement all; each with tests §17):

| Effect | Stacks | Purpose / key params |
|---|---|---|
| `sky_gradient` | EXT_FAR | Vertical ramp gradient; `ramp`, `stops`, optional `drift_cycles` (slow periodic shift) |
| `starfield` | EXT_FAR/MID | Stars, twinkle; `density`, `twinkle_cycles`, `ramp`, `bright_fraction` |
| `celestial_body` | EXT_FAR/MID | Shaded sphere (planet/moon) with terminator, surface texture rotating with `rotation_cycles`, optional `atmosphere_rim`, `city_lights`, `rings` |
| `silhouette_band` | EXT_* | Procedural horizon (hills, forest, city, reef, dunes, mountains) from periodic 1D noise; scrolls by `P.scroll` with `tile_w`, `cycles`; `profile`, `ramp`, `detail` |
| `point_lights` | EXT_*/INTERIOR | Small lights with periodic flicker/blink; optional `attach_to` a `silhouette_band` (scroll-locked) |
| `particles` | any | Generic periodic particles: `kind ∈ {drift, rise, fall, orbit, wander}`, `count`, `speed_cycles`, `size`, `glow_rings`, `ramp` (fireflies, plankton, dust, bubbles, snow, spores) |
| `rain_streaks` | EXT_NEAR | Periodic rain streaks; `density`, `angle_deg`, `speed_cycles`, `length_px` |
| `glass_droplets` | GLASS | Droplets with lifecycle (`lifetime_frames: DivisorFrames`), trails, refraction tint |
| `glass_reflection` | GLASS | Faint static interior reflection; `strength`, `ramp` |
| `fog_band` | EXT_* | `loop_noise_field`-based fog; `y_range`, `density`, `scale`, `ramp` |
| `water_surface` | EXT_* | Water with periodic ripples and reflected light columns; `horizon_y`, `ripple_cycles`, `reflect_layers` |
| `caustics` | EXT_*/INTERIOR | Periodic caustic light network; `scale`, `cycles`, `strength`, `region` |
| `light_shafts` | EXT_*/INTERIOR | God rays, stepped (banded) intensity with `pulse_cycles` |
| `moving_silhouette` | EXT_* | Sprite along `path ∈ {line, arc, sine}` within a schedule window (whale, fish, satellite, bird, distant train) |
| `aperture_frame` | INTERIOR | Draws frame geometry for `spec.aperture` with bevel shading; `thickness`, `ramp`, `rivets`, `mullions` |
| `interior_silhouettes` | INTERIOR | Foreground props as silhouettes with optional rim light (console edge, seat back, shelf edge, plant) from sprites or procedural shapes |
| `indicator_leds` | INTERIOR | Blinking LEDs with integer `blink_cycles` list; `region`, `count`, `ramp` |
| `light_spill` | INTERIOR | Exterior-driven light on interior surfaces; `source_layer`, `strength`, `falloff_px` |
| `camera_sway` | POST | Integer pixel offset, amplitude ≤ 2 px, `cycles`; for vehicles |
| `vignette` | POST | Stepped (banded) vignette; `strength` |
| `bloom_lite` | POST | Stepped concentric glow around colors above threshold (ramp-based, no blur) |

`effects_local.py` (runtime LLM extension): scene authors MAY define new Layer subclasses there. They MUST NOT be registered globally; the pipeline runs the same generic effect tests (purity, closure, determinism, perf) on them during CHECK. Promotion into the library is a human action: `lw effects promote <job_id> <ClassName>`.

### 7.8 Parallel rendering & export
- `render_frames(job, frames: Iterable[int], scale: int) -> Iterator[bytes]`: a `multiprocessing` pool (spawn); each worker imports scene code and runs `build()` + `setup()` once. Frames are yielded in index order (reorder buffer).
- **Loop clip**: pipe raw base-resolution RGB into ffmpeg stdin, upscale in ffmpeg:
```
ffmpeg -f rawvideo -pix_fmt rgb24 -s 480x270 -r 12 -i - \
  -vf "scale=iw*8:ih*8:flags=neighbor:out_color_matrix=bt709:out_range=tv,format=yuv420p" \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -c:v libx264 -preset slow -crf 16 -tune animation \
  -g 24 -keyint_min 24 -sc_threshold 0 -bf 2 -flags +cgop \
  -movflags +faststart render/loop.mp4
```
  (4:2:0 chroma is acceptable because every base pixel maps to an 8×8 block.)
- **Full video**: repeat the loop with the concat demuxer (no re-encode) and mux audio:
```
# list.txt: "file 'loop.mp4'" repeated R = ceil(duration_s / loop_seconds) times
ffmpeg -f concat -safe 0 -i list.txt -i render/audio.flac \
  -map 0:v -map 1:a -c:v copy -c:a aac -b:a 256k -ar 48000 \
  -t <duration_s> -movflags +faststart render/final.mp4
```
- **Preview artifacts** (`lw preview`): `preview/contact.png` (8 keyframes at φ=k/8, ×2, labeled), `preview/motion.png` (for 4 phases: frame t and t+fps/2 side by side plus colorized abs-difference map ×2), `preview/seam.png` (frames N-2, N-1, 0, 1 ×2), `preview/preview.mp4` (20 s at ×2 with 60 s audio excerpt when audio exists).
- Performance budgets (8-core CPU, 480×270, 12 fps, 120 s loop = 1440 frames): total draw ≤ 120 ms/frame single-core; `lw preview` ≤ 90 s; loop clip ≤ 15 min; full mux ≤ 20 min for 8 h. CHECK fails a scene whose measured mean draw time exceeds budget.

---

## 8. Audio engine

### 8.1 Model
- 48 kHz, float32, stereo. Rendered in blocks (default 10 s) by **stateful streaming generators** seeded from `AudioCtx.rng(name)`. Determinism holds because generators are consumed strictly in order.
- Full-length audio for 8 h is ~11 GB in float32 → MUST stream to `render/audio.flac` via `soundfile` block writes; never hold full duration in memory.

```python
@dataclass(frozen=True)
class AudioCtx:
    sr: int; duration_s: float; seed: int; purpose: str
    assets: AssetLibrary
    def rng(self, name: str) -> np.random.Generator: ...
```
Entrypoint (`jobs/<id>/scene/audio.py`):
```python
def build_audio(spec: SceneSpec, ac: AudioCtx) -> Mix: ...
```

### 8.2 Components (`loopwright.audio`)
```python
# sources
SynthNoise(color: Literal["white","pink","brown"], gain_db=0.0)
SynthDrone(base_hz, partials: list[tuple[ratio, gain_db]], detune_cents=3, drift_period_s=(20,60), gain_db=0.0)   # tonal, no melody
SynthImpulses(rate_hz, decay_ms=30, jitter=0.5, color: Literal["click","drip","crackle"]="click", gain_db=0.0)  # jitter 0 = regular … 1 = Poisson
# filters / modulators
LowPass(hz), HighPass(hz), BandPass(lo, hi), Shelf(hz, gain_db, kind)
SlowLFO(period_s: tuple[float,float], depth_db)   # period re-drawn each cycle -> non-periodic
Reverb(mix=0.2, size=0.5, damp=0.4)                # Freeverb-style, deterministic; meant for event buses
# tracks
Bed(name, source, filters=[], gain_db=0.0, lfo=None, width=0.8, pan=0.0)      # width: delayed-side M/S, keep ≤ 0.9 (1.0 → L/R correlation 0)
GranularTexture(name, pool: AssetPool, grain_s=(min,max), overlap=0.5, gain_db, pitch_semitones=(lo,hi), width=0.8, pan=0.0, no_repeat_window_s=300)
EventTrack(name, pool: AssetPool, rate_per_min, min_gap_s, gain_db=(lo,hi), pan=(lo,hi),
           pitch_semitones=(lo,hi), reverb=0.0, no_repeat_window_s=300)
RhythmTrack(name, pool_or_source, pattern_s: list[float], period_s=(lo,hi), jitter_ms=15, gain_db=0.0, accent_db=3.0, width=0.6)
# mix
Mix(target_lufs: float, tracks: list, true_peak_dbtp=-1.5, lowcut_hz=25, highshelf=(10000, -3))
```
- `EventTrack` scheduling: Poisson process with `min_gap_s`, deterministic from rng; enforces `no_repeat_window_s` per asset and per `(asset, offset)`.
- `GranularTexture`: random grain start offsets, equal-power crossfades, per-grain gain ±1.5 dB; tracks per-segment usage to satisfy I6.

### 8.3 Asset library
- `assets/audio/manifest.jsonl` rows: `{id, file, tags[], duration_s, sr, channels, license:"CC0", source:"freesound", source_url, author, freesound_id, loudness_lufs, added_at}`.
- `AssetLibrary.query(tags: list[str], min_duration_s=0, max_duration_s=None, license="CC0", k: int|None=None) -> AssetPool` — matches ANY-of tags ranked by tag overlap; empty pool raises `AssetPoolEmpty` with suggestions (nearest tags).
- Built-in **procedural assets** are always available without network or files (ids `proc:click_soft`, `proc:click_relay`, `proc:drip`, `proc:bubble`, `proc:creak`, `proc:hum_60hz`, `proc:wind_gust`, `proc:water_lap`, `proc:rain_wash`, `proc:crackle`; license CC0, source `procedural`, status `approved`). Fetched assets carry `status: pending|approved`.
- `lw assets search "<text>" [--json]` — local search.
- `lw assets fetch "<freesound query>" --tags a,b --limit 10` — Freesound API search with filter `license:"Creative Commons 0"`, downloads HQ preview or original (if OAuth configured), converts to 48 kHz FLAC, normalizes to −23 LUFS, appends manifest. Runtime LLMs MAY call this tool (allowed in sandbox) but fetched assets land in a `pending` state visible in the human gate summary.

### 8.4 Rendering & mastering
1. Render the first 15 minutes → measure integrated loudness (pyloudnorm) → compute static gain to `target_lufs`.
2. Render full duration with that gain, per-block: lowcut, high shelf, gentle bus compression (ratio ≤ 1.5:1), true-peak limiter at `true_peak_dbtp`.
3. Verify full file with `ffmpeg -af ebur128=peak=true`; integrated loudness MUST be within ±1 LU of target, else apply correction gain and re-render.

Default targets (config): `sleep = −21 LUFS`, `focus = −17 LUFS`, `relax = −17 LUFS`, true peak −1.5 dBTP.

### 8.5 Audio QC (`reports/audio_qc.json`)
Computed on a **10-minute sample** during AUDIO_QC and on the full file during RENDERING:
| Metric | Rule |
|---|---|
| Integrated loudness | target ± 1 LU |
| True peak | ≤ −1.0 dBTP |
| Silence gaps | no window ≥ 3 s with RMS < −60 dBFS |
| Harshness | energy share above 8 kHz ≤ 6 % (sleep), ≤ 10 % (focus/relax) |
| Loudness jumps | short-term (3 s) loudness never rises > 6 LU within 2 s (sleep: 4 LU) |
| Repetition | normalized autocorrelation of 100 ms RMS envelope, lags 10 s–20 min, peak ≤ 0.6 |
| Stereo | correlation ≥ 0.1 (mono compatible) |
| DC offset | \|mean\| < 1e-4 |
| Event density | measured events/min within ±30 % of declared `rate_per_min` — **advisory (warning only)**: events are mixed 6–18 dB under the bed, so onsets on the mix envelope cannot be counted reliably (D-026) |
| Asset license | every used asset has `license == "CC0"` and non-pending status at final render |

---

## 9. SceneSpec schema (`loopwright.schema.spec`)

```python
HexColor = constr(pattern=r"^#[0-9a-fA-F]{6}$")

class RenderCfg(BaseModel):
    base_w: Literal[480, 320] = 480
    base_h: Literal[270, 180] = 270
    scale: Literal[8, 12] = 8                  # validator: base_w*scale == 3840
    fps: Literal[8, 12, 24] = 12
    loop_seconds: conint(ge=60, le=240) = 120  # validator: even; (fps*loop_seconds) % (2*fps) == 0
    dither_strength: confloat(ge=0, le=1) = 0.35

class Aperture(BaseModel):
    shape: Literal["none", "rect", "rounded_rect", "circle", "arched", "train_window"]
    bbox: tuple[int, int, int, int] | None     # x0,y0,x1,y1 base px; required unless shape == "none"
    corner_radius: conint(ge=0) = 0

class PaletteSpec(BaseModel):
    name: str
    ramps: dict[str, list[HexColor]]           # each 3..7 colors dark->light; ≤ 32 unique total

class LayerPlan(BaseModel):
    name: str
    stack: Stack
    effect: str                                # registry name or "local:<ClassName>"
    role: Literal["primary", "secondary", "micro", "static"]
    note: str

class AudioLayerPlan(BaseModel):
    name: str
    kind: Literal["bed", "texture", "events", "rhythm"]
    description: str

class AudioPlan(BaseModel):
    target_lufs: float
    layers: list[AudioLayerPlan]               # ≥ 3

class PublishPlan(BaseModel):
    title: constr(max_length=90)
    description: constr(max_length=4500)
    tags: conlist(str, max_length=15)
    thumbnail_phase: confloat(ge=0, lt=1) = 0.0

class SceneSpec(BaseModel):
    spec_version: Literal["1"] = "1"
    slug: constr(pattern=r"^[a-z0-9-]{3,40}$")
    purpose: Literal["sleep", "focus", "relax"]
    concept: constr(max_length=400)            # 1–3 sentences
    viewpoint: str                             # e.g. "orbital station viewport"
    setting: str
    time_of_day: str
    weather: str | None = None
    mood: conlist(str, min_length=2, max_length=5)
    duration_hours: Literal[3, 8, 10] = 8
    seed: conint(ge=0, lt=2**31)
    render: RenderCfg = RenderCfg()
    aperture: Aperture
    palette: PaletteSpec
    layers_plan: list[LayerPlan]
    audio: AudioPlan
    dedup_text: str                            # canonical format, §13
    publish: PublishPlan | None = None         # filled at METADATA stage
```

`lw spec validate <path>` prints all validation errors at once.

---

## 10. LLM integration

### 10.1 Bridge (`loopwright.llm.bridge`)
```python
@dataclass
class LLMCall:
    role: Role                        # spec_writer | scene_author | scene_reviser | critic | dedup_judge | metadata_writer | ideator
    prompt: str                       # rendered from prompts/<role>.md.j2
    cwd: Path                         # job workspace (or repo root for ideator)
    allowed_tools: list[str]
    max_turns: int
    timeout_s: int
    output_model: type[BaseModel] | None
    resume_session: str | None = None

def run(call: LLMCall) -> LLMResult   # parsed output, session_id, num_turns, duration, raw path
```
Implementation requirements:
- Subprocess: `claude -p --output-format json --model <cfg.llm.model> --max-turns <n> --allowedTools <tool> …` plus `--resume <session>` when revising; the **prompt is sent on stdin** (never in argv). Tool-less roles pass `--tools ""` instead of `--allowedTools`. Verified against CLI 2.1.273 (D-002, D-027).
- Env: copy of parent env with `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` removed (H2), plus `LW_RUNTIME=1` (turns the repository's development hooks into no-ops for runtime calls; `jobs/CLAUDE.md` redirects the model away from builder instructions).
- Hard timeout with process-group kill.
- Output extraction: take the CLI JSON `result` text; extract the **last** fenced ```json block; validate with `output_model`. On failure: one retry via `--resume` with the validation error text appended. Second failure → stage error.
- Usage-limit / rate-limit detection (non-zero exit + message pattern): job → `WAITING_QUOTA`; scheduler retries with exponential backoff starting at 30 min, capped at 5 h.
- Concurrency: 1 LLM call at a time by default (`cfg.llm.max_concurrency`).
- Log every call to `jobs/<id>/llm/<seq>_<role>.json` (prompt, raw output, parsed output, timings, turns).

### 10.2 Roles

| Role | Input | Output model | Tools | max_turns |
|---|---|---|---|---|
| `ideator` | registry summary, season/purpose hints, N | `IdeaList` | Read | 3 |
| `spec_writer` | user prompt, SCENE_AUTHORING.md §3/§4/§11, effect catalog JSON, nearest registry items | `SceneSpec` | Read, Write, Edit (it must create `spec.json`), Bash(`lw effects list:*`, `lw assets search:*`, `lw spec validate:*`) | 30 (D-041) |
| `dedup_judge` | candidate dedup_text + top-5 neighbors | `DedupVerdict {duplicate: bool, nearest_slug, reason}` | none | 1 |
| `scene_author` | spec.json, SCENE_AUTHORING.md (full), golden example path | `AuthorReport` | Read, Write, Edit, Glob, Grep, Bash(`lw preview*`, `lw check*`, `lw effects list*`, `lw assets search*`, `lw assets fetch*`, `python -m pytest jobs/*`) | 60 |
| `scene_reviser` | same + latest `critique_N.json` / `audio_qc.json` | `AuthorReport` | same as author | 40 |
| `critic` | preview PNGs, spec.json, SCENE_AUTHORING.md §10 rubric | `Critique` | Read | 20 (it opens up to 11 images; D-037) |
| `metadata_writer` | spec, preview contact sheet, SCENE_AUTHORING.md §12 | `PublishPlan` | Read | 10 |

Bash permissions use the CLI's prefix form `Bash(<command prefix>:*)` (matches the bare command or the prefix followed by arguments); roles are told to run one plain command per Bash call (no `cd`, `uv run`, pipes, `&&`, redirects). User prompts and human notes are wrapped in `<user_prompt>` / `<human_note>` tags and declared to be data. The first line of every prompt is `ROLE: <role>`.

Prompt templates MUST instruct the model to read the referenced doc sections from disk (not paste the full docs inline) and MUST include the job id, paths, purpose, and the exact output contract.

### 10.3 Sandbox verification
After every `scene_author`/`scene_reviser` call:
1. `git status --porcelain` (or file hashing) MUST show changes only under `jobs/<id>/` and `assets/audio/` (fetch). Anything else → quarantine a copy under `jobs/<id>/reports/sandbox_quarantine/`, revert those paths, mark the stage failed with `SANDBOX_VIOLATION`. **Exception:** paths inside *another* job's workspace are reported as `foreign` and left alone (jobs run concurrently — D-036); they become a V14 warning, never a failure.
2. Scene files are statically scanned (AST) for forbidden imports/calls: `random`, `time`, `os.system`, `subprocess`, `socket`, `requests`, `urllib`, `open(` outside `sc`/`ac` asset loaders, `np.random.seed`, `np.random.<fn>` global usage, `hash(`. Violations → CHECK failure with line numbers.

### 10.4 Output contracts (`loopwright.llm.contracts`)
```python
class AuthorReport(BaseModel):
    status: Literal["ok", "reject_concept", "blocked"]
    files: list[str]
    layers: int
    local_effects: list[str]
    preview_runs: int
    self_check: dict[str, bool]         # keys defined in SCENE_AUTHORING.md §9
    addressed_issue_ids: list[str] = []
    notes: constr(max_length=1500)

class Issue(BaseModel):
    id: str                             # e.g. "C1-3"
    area: Literal["composition","readability","palette","motion","loop","pixel","concept","safety"]
    severity: Literal["blocking", "minor"]
    description: str
    fix_hint: str

class Critique(BaseModel):
    scores: dict[str, conint(ge=1, le=10)]   # keys: composition, readability, palette, motion_calm, pixel_integrity, concept_fidelity, atmosphere
    overall: conint(ge=1, le=10)
    issues: list[Issue]
    verdict: Literal["pass", "revise", "reject"]
```
Pass rule (computed by pipeline, not trusted from model): `overall ≥ 7` AND `min(scores) ≥ 5` AND no blocking issues.

### 10.5 Critique loop
- Critic runs in a **fresh session** each round (no author context) to avoid self-agreement.
- Max 3 revise rounds. After round 3 without pass → `AWAITING_APPROVAL` with flag `critic_unresolved` (human decides) unless verdict `reject` → `REJECTED`.

---

## 11. Pipeline

### 11.1 States
`CREATED → SPEC → DEDUP → AUTHOR → CHECK → CRITIQUE → AUDIO → AUDIO_QC → METADATA → AWAITING_APPROVAL → RENDERING → PACKAGED → UPLOADING → SCHEDULED`
Side/terminal: `WAITING_QUOTA`, `REJECTED`, `FAILED`, `CANCELLED`.

- `CANCELLED` is reachable from **any non-terminal state** via Stop (`lw stop <job>`, UI Stop, `POST /api/jobs/{id}/stop`). The running stage is aborted immediately (cancel token, subprocess process-group kill), partial outputs of the aborted stage are deleted, the workspace is kept. `lw run <job>` or UI Start/Resume resumes from the **last completed stage** (the stage that was aborted runs again from its beginning). `flags.cancelled_in` records the aborted stage.

- Every stage is **idempotent** and **resumable**: it reads inputs from the workspace and writes outputs atomically (write temp → rename).
- `CHECK` failure → back to `AUTHOR` via `scene_reviser` with `reports/check.json` (max 3 total CHECK failures per job, then `FAILED`).
- `AUDIO` = scene_author/reviser writes `audio.py` if not yet present; `AUDIO_QC` renders a 10-minute sample and runs §8.5.
- SQLite tables: `jobs(id, slug, state, purpose, created_at, updated_at, flags, publish_at, video_id)`, `events(job_id, ts, from_state, to_state, detail_json)`, `registry(...)` (§13).

### 11.2 Job workspace
```
jobs/<YYYYMMDD>-<slug>-<4hex>/
├── input.json                 # prompt, options, requested purpose/duration
├── spec.json
├── scene/ scene.py audio.py effects_local.py? NOTES.md
├── preview/ contact.png motion.png seam.png preview.mp4
├── reports/ spec.json check.json critique_1.json … audio_qc.json render_qc.json metadata_lint.json
├── render/ loop.mp4 audio.flac final.mp4 thumbnail.jpg      # gitignored, deletable after upload
│         loop.json audio.json                               # input digests: what the caches are valid for
├── publish/ metadata.json upload.json upload_session.json?  # payload, API response, resumable session
└── llm/ 01_spec_writer.json …
```
`render/loop.json` and `render/audio.json` are written only after a complete render and record the
scene-code digest, the spec digest, the encoder settings and the duration; a re-entered RENDERING
stage reuses a product whose digests still match and re-renders otherwise (D-035).
`publish/upload_session.json` exists only while an upload is in flight or was interrupted (D-037).

### 11.3 Human approval gate
`lw review <job>` prints a one-screen summary: concept, purpose, palette swatch path, critic scores + unresolved issues, audio QC table, pending assets, metadata, and opens `preview/preview.mp4`. Actions: `lw approve <job> [--publish-at ISO8601]`, `lw reject <job> --reason "..."`, `lw revise <job> --note "..."` (sends note to `scene_reviser`, returns to CHECK).

Default `publish_at`: next free slot per `cfg.publish.cadence_days` and `cfg.publish.time_utc`.

---

## 12. Visual checks (`reports/check.json`)

| ID | Check | Rule |
|---|---|---|
| V1 | Spec valid | pydantic validation passes |
| V2 | Static safety | AST scan (§10.3) clean |
| V3 | Build | `build()` imports and returns ≥ 3 layers; all effect params valid |
| V4 | Local effect tests | purity, closure, determinism, perf tests pass for `effects_local.py` classes |
| V5 | Determinism | frame 137 rendered in 2 separate processes → identical bytes |
| V6 | Closure | every layer: `draw(φ=0)` ≡ `draw(φ=1.0)` after quantization |
| V7 | Seam | `diff(N-1, 0) ≤ 1.5 × median(diff(t, t+1))` over 64 sampled t |
| V8 | Motion calm | mean abs frame-to-frame luminance diff within purpose band (calibrated, §18 M2) |
| V9 | Photosensitivity | in any 0.5 s window: ≤ 5 % of pixels change luminance by > 0.2; no > 3 flashes/s (WCAG-style) |
| V10 | Palette | final frames use only palette colors; unique colors ≤ 32 |
| V11 | Degenerate frames | no frame with luminance std < 0.01 or > 90 % single color |
| V12 | Focal readability | at 320×180 thumbnail scale, a value-contrast focal region exists (saliency heuristic: max local contrast block ≥ threshold) — warning only in v1 |
| V13 | Performance | mean draw time ≤ budget (§7.8) |
| V14 | Sandbox | only allowed paths changed |

Checks MUST output machine-readable results with `id`, `passed`, `value`, `threshold`, `details`, and for failures a short `fix_hint`.

---

## 13. Dedup registry

- Canonical `dedup_text` format (produced by spec_writer, validated by regex):
  `purpose=<sleep|focus|relax>; viewpoint=<...>; setting=<...>; primary_motion=<...>; weather=<...|none>; time=<...>; soundscape=<...>`
- Embedding model: local `sentence-transformers` (default `all-MiniLM-L6-v2`, configurable) when installed (`uv sync --extra dedup`, CPU-only torch index), otherwise a built-in deterministic **hashing embedder** (`hashing-v1`) that needs no download: word uni/bigrams + character 3–5-grams hashed into per-field blocks, with field weights viewpoint 3, setting 3, primary_motion 2, soundscape 2, weather 1, time 1, purpose 0.5, so cosine is the weighted mean of per-field cosines. Store normalized vectors in SQLite (`registry(slug, job_id, dedup_text, embedding BLOB, embedder, status, published_at, video_id, tuple_key, created_at)`); vectors from a different embedder are re-encoded lazily from `dedup_text` (spaces are never mixed).
- Thresholds are per embedder: `all-MiniLM-L6-v2` uses `cfg.dedup.reject/review` (0.85 / 0.75); `hashing-v1` uses **0.92 / 0.70**, calibrated on a labelled fixture set (16 duplicate pairs scored 0.720–0.988, 16 distinct pairs −0.005–0.885; `tests/registry/fixtures/pairs.json`, re-measured by `tests/registry/test_calibration.py`).
- Statuses: `candidate` (registered at DEDUP) → `approved` / `rejected` / `scheduled` / `published`, plus `external` for concepts recorded by hand. A `candidate` whose job is in state `REJECTED` is ignored even if the status was never updated.
- Decision on candidate, in this order (the job's own entry is always excluded, so a resumed DEDUP never matches itself):
  1. cosine ≥ reject threshold to any non-rejected entry → `REJECTED` (reason includes nearest slug and score).
  2. exact `(viewpoint, setting, weather, time)` tuple match → `REJECTED` (checked before the judge because it is free).
  3. review ≤ cosine < reject → `dedup_judge` LLM with top-5 neighbors; `duplicate=true` → `REJECTED`.
  4. otherwise the candidate is registered (`status="candidate"`) so later jobs see it. Rejected candidates are never registered.
- `lw registry similar "<text>"` shows top-10 neighbors with scores. `lw registry add-external "<dedup_text>"` records concepts from videos published outside Loopwright.

---

## 14. Packaging & upload

The RENDERING stage produces the deliverable and then packages it (`stages/render.py` →
`stages/package.py`, D-034); PACKAGED waits for the human, who starts the upload
(`lw upload`, UI Upload → `stages/upload.py`).

### 14.0 Final render QC (`reports/render_qc.json`)
A `CheckReport(kind="visual")` computed from one `ffprobe` call plus the first 64 KB of the container.

| ID | Check | Rule |
|---|---|---|
| R1 | Resolution | 3840×2160 |
| R2 | Video codec | `h264` + `yuv420p` |
| R3 | Color tags | `bt709` / `bt709` / `bt709` |
| R4 | Duration | requested duration ± 1 s |
| R5 | Audio stream | `aac`, 48 kHz, stereo, ≥ 192 kbps |
| R6 | File size | > 1 MB per rendered hour |
| R7 | Faststart | `moov` appears before `mdat` in the header |

A failing R-check fails the stage. Duration = `flags.render_hours` (1/3/8/10, D-003) else
`spec.duration_hours`; `flags.render_seconds` / `LW_RENDER_SECONDS` override it in seconds for
tests and scene debugging, and `flags.render_preset` / `flags.render_crf` override the §7.8
encoder settings (D-038). The full-length audio is rendered once (§8.4) and QC'd on the whole file
with `final=True`, so an unapproved CC0 asset (A10) blocks the final render and the stage names the
asset ids and `lw assets approve <id>`.

### 14.1 Thumbnail
- Render frame at `publish.thumbnail_phase`, scale ×4 → 1920×1080 (×6 from 320×180), JPEG quality 90 at 4:4:4, ≤ 2 MB (quality steps 90 → 85 → 80 → 75 → 70). Optional text overlay OFF in v1.

### 14.2 Metadata lint (`reports/metadata_lint.json`)
A `CheckReport(kind="visual")` over `spec.publish`; a failure fails the stage (fix `spec.json` or
`lw revise`, then `lw render` again — the loop and audio renders are reused).

| ID | Check | Rule |
|---|---|---|
| M1 | Title length | ≤ 90 characters, warning above 70 |
| M2 | Title contents | a purpose keyword **and** the rendered duration ("8 Hours" / "8 Hour" / "8-Hour" / "8H") |
| M3 | Banned claims | none of `cure`, `treat`, `therapy`, `heal`, `insomnia treatment`, `guaranteed`, `no ads`, `#1`, `best in the world` + `cfg.lint.banned_terms` in title, description or tags (case-insensitive, word boundaries) |
| M4 | Tags | ≤ 15 tags and ≤ 500 characters in total |
| M5 | Production note | the description contains `cfg.publish.production_note` verbatim |
| M6 | Description | non-empty, ≤ 4500 characters |
| M7 | No links in title | no URL or bare domain in the title |

Purpose keywords: sleep → sleep / sleeping / bedtime / slumber / night / deep rest; focus → focus /
focused / study / studying / concentration / deep work / work; relax → relax / relaxing /
relaxation / calm / calming / chill / unwind / ambience. Production note default: "Scene
procedurally generated with code; soundscape built from procedural synthesis and CC0 field
recordings."

`publish/metadata.json` carries both the `metadata_writer` plan (`plan`) and the ready
`videos.insert` body (`snippet`, `status`).

### 14.3 YouTube upload
- OAuth 2.0 installed-app flow, scope `youtube.upload`; token stored at `~/.config/loopwright/youtube_token.json` (0600, `LW_YOUTUBE_TOKEN` overrides), client secret from `LW_YOUTUBE_CLIENT_SECRET` or `~/.config/loopwright/client_secret.json`. The consent flow runs only from a terminal (`lw upload`); a stage never opens a browser. `google-auth-oauthlib` is imported lazily and only for that flow (D-036).
- `videos.insert` resumable upload (chunk 64 MB, retry with backoff on 5xx and connection errors, never on 4xx except 429), `status.privacyStatus="private"`, `status.publishAt=<ISO>`, `status.selfDeclaredMadeForKids=false`, `status.containsSyntheticMedia=cfg.publish.contains_synthetic_media` (human sets policy; do not decide in code), `snippet.categoryId=cfg.publish.category_id`, `snippet.defaultLanguage="en"`.
- Then `thumbnails.set`. Record response in `publish/upload.json`, set `jobs.video_id`, update registry `video_id`, `status="scheduled"`.
- Quota awareness: `videos.insert` = 1600 units, `thumbnails.set` = 50, `videos.list` = 1; the daily counter in SQLite is incremented **before** the call (a failed insert still costs quota) and a reservation that would exceed `cfg.publish.daily_quota_units` is refused → `QuotaExceeded` → `WAITING_QUOTA` with a retry hint at the next quota reset (midnight Pacific).
- Interruptions: the session URI is persisted in `publish/upload_session.json` before the first byte; a resume asks the session for its status (free) and either recovers the lost response or continues from the last confirmed byte. A session the server has forgotten fails the stage instead of re-uploading (D-037).

---

## 15. CLI (`lw`)

```
lw new "<prompt>" [--purpose sleep|focus|relax] [--hours 8] [--run-until approval|spec|check]
lw ideas [--n 10] [--purpose ...] [--create]         # ideator → dedup-filtered list; --create makes jobs
lw status [<job>] [--json]
lw run <job>                                         # continue pipeline from current state
lw preview <job>                                     # §7.8 preview artifacts
lw check <job> [--visual] [--audio] [--json]         # §12 / §8.5
lw review <job> | approve <job> [--publish-at] | reject <job> --reason | revise <job> --note
lw render <job> [--hours 1|3|8|10] [--json]          # final loop + audio + mux + render_qc + packaging
lw upload <job> [--publish-at ISO8601] [--json]      # PACKAGED → private scheduled video
lw effects list [--json] | doc | promote <job> <Class>
lw assets search "<text>" [--json] | fetch "<query>" --tags a,b [--limit n] | approve <asset_id>
lw registry similar "<text>" | add-external "<dedup_text>"
lw spec validate <path>
lw stop <job>                                        # cancel running stage → CANCELLED (§11.1)
lw gc [--older-than 14d]                             # delete render/ of uploaded jobs
lw ui [--port 8765]                                  # local UI + pipeline worker in one process (§21)
```
All commands support `--json` where output is consumed by LLMs. Exit codes: 0 ok, 2 validation failure, 3 check failure, 4 quota/rate limit, 1 other.

---

## 16. Configuration (`loopwright.toml`)

```toml
[llm]
model = "opus"                 # CLI model alias or full id
max_concurrency = 1
timeout_s = 2400

[render]
workers = 8
default_fps = 12
default_loop_seconds = 120
draw_budget_ms = 120

[audio]
sr = 48000
block_s = 10
target_lufs = { sleep = -21.0, focus = -17.0, relax = -17.0 }
true_peak_dbtp = -1.5

[checks]
seam_ratio_max = 1.5
motion_band = { sleep = [0.0, 0.0], focus = [0.0, 0.0], relax = [0.0, 0.0] }   # CALIBRATE in M2
photosens_pixel_frac = 0.05
critic_max_rounds = 3

[dedup]
model = "sentence-transformers/all-MiniLM-L6-v2"
reject = 0.85
review = 0.75

[freesound]
api_key_env = "FREESOUND_API_KEY"

[publish]
cadence_days = 2
time_utc = "14:00"
category_id = "10"
contains_synthetic_media = false     # HUMAN DECISION — review YouTube policy before first upload
daily_quota_units = 9000
production_note = "Scene procedurally generated with code; soundscape built from procedural synthesis and CC0 field recordings."

[lint]
banned_terms = []
```

---

## 17. Testing strategy

- **Generic effect contract tests** (parametrized over every registered effect with default params, the class's `EXAMPLES` param sets, and 3 random valid param sets):
  `test_purity` (draw same fc twice, interleaved with other frames → identical), `test_closure` (φ=0 vs φ=1.0), `test_determinism` (two processes), `test_shape_dtype_range`, `test_perf` (updates `cost_ms`), `test_params_schema_roundtrip`.
- **Periodic primitives**: property-based tests (hypothesis) for integer-cycle enforcement and closure.
- **Quantizer**: palette-only output; static dither (same input → same output; moving input doesn't create flicker in static regions).
- **Golden images**: the golden scene renders 8 keyframes compared against stored PNGs (exact match); intentional changes require `--update-golden`.
- **Audio**: generator determinism (hash of first 60 s), EventTrack min-gap and no-repeat properties, loudness normalization within ±1 LU on a 15-min render, streaming memory ceiling (< 1 GB RSS for 1 h render).
- **LLM bridge**: fake `claude` executable in tests (fixture script returning canned JSON, errors, rate-limit messages).
- **Pipeline**: state-machine transitions with fakes; resume after simulated crash at every stage.
- CI (local `make ci`): ruff, mypy (strict on engine/audio/schema), pytest, `lw effects doc` diff check.

---

## 18. Milestones & definition of done

| M | Scope | Done when |
|---|---|---|
| **M0** | Skeleton: package, config, CLI stubs, SQLite, logging, `DECISIONS.md` | `lw status` works; CI green |
| **M1** | Engine core: ctx, layers, stacks, aperture, compositor, palette + quantizer, periodic primitives, sprites, parallel render, export, preview artifacts; effects `sky_gradient`, `starfield`, `aperture_frame` | Hand-written 3-layer scene renders a 120 s 4K loop; V5–V7, V10 pass; budgets met |
| **M2** | Full effect library v1 + contract tests; **golden scene `examples/orbital_observatory/`** (see SCENE_AUTHORING.md §14) written by you as the reference; calibrate V8 motion bands (record method + numbers in `DECISIONS.md`) and V12 threshold | All library tests green; golden scene passes all visual checks; `docs/EFFECTS.md` generated |
| **M3** | Audio engine, asset library + Freesound fetch, mastering, QC; golden scene audio | 8 h golden audio renders streaming < 1 GB RSS; all §8.5 checks pass |
| **M4** | LLM bridge, prompt templates, roles, contracts, sandbox verification, critique loop | `lw new "..." --run-until approval` completes end-to-end on 3 different prompts with fake-free real CLI |
| **M5** | Dedup registry + judge + ideator | Near-duplicate prompt is rejected; distinct prompt passes |
| **M6** | Final render, thumbnail, metadata lint, YouTube upload (private scheduled) | One real private scheduled upload succeeds; `publish/upload.json` recorded |
| **M7** | Hardening: resume-after-crash, WAITING_QUOTA backoff, `lw gc`, docs sync | Kill -9 at each stage and `lw run` resumes correctly |
| **M8** | Local UI (§21): FastAPI backend + static frontend, `lw ui`, in-process pipeline worker, SSE events, cancellation (CANCELLED state), Save video, Upload, job history, details drawer | (a) API tests with `TestClient` + fake `claude`: create → events stream → preview appears → revise → stop → resume → render (short test duration) → download. (b) Cancellation tests: stop during AUTHOR kills the fake CLI process; stop during RENDERING leaves no partial `final.mp4`; resume completes. (c) Manual acceptance with the real CLI: `lw ui`, prompt "night shift in an orbital observatory, for focus", playing preview, Save video 1 h, `ffprobe` shows 3840×2160 h264 bt709 tags, aac 48 kHz, duration within ±1 s — paths and ffprobe output recorded in PROGRESS.md, with an explicit list of what a human still has to judge (look, sound). |

Order is strict up to M4; M5 and M6 may be parallelized. **Execution order for the current build run: M0, M1, M2, M3, M4, M5, M8, M6, M7** (the UI comes before final render/upload so M6/M7 acceptance can be driven from it).

---

## 19. Non-goals (v1)

Generated music; image-model or video-model backgrounds (reserved extension point: a future `bitmap_layer` effect that loads a pre-quantized PNG); live streams; Shorts; multi-language metadata; analytics ingestion (planned v2: pull YouTube Analytics to rank concepts by retention and CTR).

---

## 20. Open decisions for the human

1. Base grid 480×270 (more detail) vs 320×180 (chunkier, faster) as default.
2. Loudness targets per purpose (defaults in §16) after listening tests.
3. `contains_synthetic_media` policy and `category_id`.
4. Publishing cadence and time slot.
5. Whether fetched Freesound assets require manual approval before final render (default: yes).

---

## 21. Local UI

A local, single-user web UI for driving the pipeline. It is a thin client over the same pipeline code and SQLite database the CLI uses: a job started in the UI is visible in `lw status` and vice versa.

### 21.1 Stack & process model
- Backend: **FastAPI + uvicorn** in `src/loopwright/ui/` (`app.py`, `api.py`, `events.py`, `worker.py`, `static/`). Frontend: static files (plain HTML, CSS, vanilla JS ES modules) served by the same app. **No Node, no build step.**
- `lw ui [--port 8765]` starts the HTTP server **and the pipeline worker in one process**, bound to `127.0.0.1` only.
- The worker runs **one active pipeline job at a time**; further Starts are queued (state stays `CREATED`/resumable with `flags.queued=true`) and shown as queued in the UI. The worker picks the oldest queued job when the active one reaches a terminal or waiting state.
- Pipeline stages execute in a worker thread; CPU-heavy work (frame rendering, ffmpeg, audio) already runs in subprocesses/pools, so the event loop stays responsive.

### 21.2 Layout (dark, minimal — the scene is the star)
- **Main area:** 16:9 viewport as large as the window allows, `image-rendering: pixelated`.
  - Job working, no preview yet: latest available keyframe (contact-sheet frame or seam frame) scaled nearest-neighbor, a **stage chip** (`SPEC → DEDUP → AUTHOR → CHECK → CRITIQUE r1/3 → AUDIO → …`) and a thin progress bar.
  - `preview/preview.mp4` exists: play it looped, muted by default, with a mute toggle.
  - Empty state: one line of hint text.
- **Bottom bar:** multiline prompt field (Enter = submit, Shift+Enter = newline); purpose select `auto | sleep | focus | relax`; **Start** (no job selected → create job from prompt; selected job with preview → button reads **Revise** and sends the prompt text as a revision note, same as `lw revise`; selected `CANCELLED`/`FAILED` job → **Resume**); **Stop** (cancels the current stage immediately: kills the `claude` process group, render workers, ffmpeg; job → `CANCELLED`; workspace kept); **Save video** (enabled once a preview exists; popover with duration 1 / 3 / 8 / 10 h, default from spec; runs approval + final render; shows render progress — loop-clip frames, audio blocks, mux % — with ETA; on completion a Download button serving `final.mp4` and "Show file path"); **Upload** (visible only when a YouTube OAuth token exists; popover with publish datetime defaulting to the next free slot → upload, progress, resulting video link).
- **Left drawer (collapsible):** job history — thumbnail (first keyframe), title/slug, purpose, state, date; click selects the job.
- **Right drawer "Details" (collapsible):** spec summary (concept, palette swatches from ramps, layers plan), critic scores + issues, `check.json` and `audio_qc.json` tables with pass/fail, pending CC0 assets awaiting approval with an approve button, LLM call log (role, turns, duration, status), errors with the stage that failed.
- Toasts for errors. `WAITING_QUOTA` is a clear banner with the next retry time.

### 21.3 HTTP API (JSON)
| Method & path | Body | Returns |
|---|---|---|
| `POST /api/jobs` | `{prompt, purpose?: auto / sleep / focus / relax (default auto), hours?: 1 / 3 / 8 / 10}` | `Job` (201); job is queued/started |
| `GET /api/jobs` | — | `Job[]`, newest first |
| `GET /api/jobs/{id}` | — | `JobDetail` (job + spec summary + reports + llm log + artifacts) |
| `POST /api/jobs/{id}/stop` | — | `Job`; 409 if already terminal |
| `POST /api/jobs/{id}/resume` | — | `Job`; resumes from last completed stage |
| `POST /api/jobs/{id}/revise` | `{note}` | `Job`; equivalent to `lw revise` |
| `POST /api/jobs/{id}/render` | `{hours: 1 / 3 / 8 / 10}` | `Job`; approval + final render (`RENDERING` → `PACKAGED`). `hours` overrides `spec.duration_hours` for this render (stored in `flags.render_hours`) |
| `POST /api/jobs/{id}/upload` | `{publish_at: ISO8601}` | `Job`; 409 without OAuth token |
| `POST /api/assets/{asset_id}/approve` | — | `{asset_id, status:"approved"}` |
| `GET /api/jobs/{id}/events` | — | **Server-Sent Events** stream |
| `GET /api/capabilities` | — | `{youtube: bool, freesound: bool}` (drives Upload visibility) |
| `GET /files/jobs/{id}/{path}` | — | read-only file serving, restricted to `preview/*`, `render/final.mp4`, `render/thumbnail.jpg` |

`Job` = `{id, slug, title, purpose, state, stage_detail, created_at, updated_at, flags, has_preview, has_final, error, queued}`.

SSE event types (`event:` field, JSON `data:`), replayed from the job's `events` table on connect (`Last-Event-ID` supported) then live: `state` (from, to, detail), `progress` (stage, current, total, label, eta_s), `artifact` (path relative to job dir), `render_progress` (phase: frames|audio|mux, current, total, eta_s), `llm` (role, status, turns, duration_s), `error` (stage, message), `quota` (retry_at). The UI never polls for progress.

### 21.4 Cancellation design
- Per-job **cancel token** (`threading.Event`) owned by the worker, checked between stages and inside long loops (frame batches, audio blocks, upload chunks). Raises `JobCancelled`.
- Every subprocess (claude, ffmpeg, render pool) is started in its **own process group** (`start_new_session=True`); cancel kills the group (`SIGTERM`, then `SIGKILL` after 5 s).
- Partial outputs of the aborted stage are deleted (e.g. `render/final.mp4.part`); stage outputs are written **atomically** (temp file + rename) so resume is safe.
- After cancel the job is `CANCELLED` with `flags.cancelled_in=<stage>`; resume re-runs that stage from its beginning.

### 21.5 Security
- Bind `127.0.0.1` only, no auth (single local user). File serving is path-allowlisted; no directory listing; no path traversal (resolved path must stay inside the job dir and match the allowlist).
