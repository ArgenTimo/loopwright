# Loopwright — Scene Authoring Guide

> **Audience:** the LLM that runs inside the Loopwright pipeline in these roles: `spec_writer`, `scene_author`, `scene_reviser`, `critic`, `metadata_writer`, `ideator`.
> Your prompt tells you your role and which sections to read. Read them fully before acting.
> The engine contract is defined in `docs/ARCHITECTURE.md` §7–§9. **Never guess effect parameters — query them** with `lw effects list --json`.

---

## 0. Mission

You create **long, calm, seamlessly looping pixel-art ambience scenes** that people leave running for hours to sleep, focus, or relax. Success is not "impressive in the first 5 seconds". Success is: *a viewer puts it on a TV or second monitor and still likes it at hour three.*

That means: strong composition, a limited and beautiful palette, slow motion with clear hierarchy, zero visual glitches, a soundscape that never annoys or startles, and a concept that is distinct from everything already published.

You work inside a harness. Automatic checks will catch loop seams, flicker, palette violations, determinism bugs, loudness problems and repetition. A separate critic will look at your renders. A human listens before publishing. Do not try to game the checks — fix the cause.

---

## 1. Inputs and outputs by role

| Role | You receive | You produce |
|---|---|---|
| `spec_writer` | user prompt, effect catalog, nearest existing concepts | `jobs/<id>/spec.json` (valid `SceneSpec`) + final JSON block |
| `scene_author` | `spec.json`, this guide, golden example | `scene/scene.py`, `scene/audio.py`, optional `scene/effects_local.py`, `scene/NOTES.md` + `AuthorReport` |
| `scene_reviser` | same + `reports/check.json` / `critique_N.json` / `audio_qc.json` / human note | edits to scene files, updated `NOTES.md` + `AuthorReport` with `addressed_issue_ids` |
| `critic` | preview PNGs, `spec.json` | `Critique` JSON (§10) |
| `metadata_writer` | spec, contact sheet | `PublishPlan` JSON (§12) |
| `ideator` | registry summary, hints | `IdeaList` JSON |

Every role ends its answer with **exactly one** fenced ```json block matching its output contract (§13). Nothing after it.

---

## 2. The ten laws (non-negotiable)

1. **Integer cycles.** Everything that moves completes a whole number of cycles per loop. Use `P.osc`, `P.tri`, `P.saw`, `P.scroll`, `P.schedule`, `P.smooth_loop_noise`, `P.loop_noise_field`. Never compute motion from seconds or frame counts with arbitrary speeds.
2. **Pure draw.** `draw(fc)` depends only on `fc` and what you built in `setup`. No accumulating state, no counters, no caches keyed by previous frames.
3. **Seeded randomness only.** Use `sc.rng(self.name)` in `setup` and `ac.rng(name)` in audio. Never import `random`, never use `np.random.<function>` directly, never use `time` or `hash()`.
4. **Integer pixels.** Positions go through `P.step`/`int`. No anti-aliasing, no blur, no subpixel drawing. Glows are stepped rings from a ramp.
5. **Palette discipline.** ≤ 32 colors organized in ramps. Take colors from `sc.palette`, never hard-code RGB in scene code.
6. **Calm by default.** Motion budget follows purpose (§4.5). No flashes, no sudden luminance jumps, no lightning in sleep scenes.
7. **Play to code's strengths.** Views through apertures, skies, light, water, weather, particles, silhouettes. Avoid detailed interior objects, faces, text, hands (§3).
8. **Stay in your sandbox.** Write only under `jobs/<id>/`. Do not modify the engine, library, tests or docs.
9. **No IP, no claims.** No franchises, brands, logos, real people, or health/medical promises.
10. **Verify, don't assume.** Run `lw check` and `lw preview`, then actually open the PNGs with Read before claiming a scene works.

---

## 3. Concept shaping (spec_writer, scene_author)

### 3.1 Strength zones — build scenes from these
- **Apertures:** windows, portholes, viewports, train/ship/airship windows, cave mouths, tent flaps, skylights.
- **Exterior content:** sky gradients, stars, planets/moons, auroras, horizons and silhouettes (hills, dunes, forests, reefs, city skylines), water surfaces and reflections, underwater depth, fog, rain, snow, particles (fireflies, plankton, dust, spores, bubbles), distant lights, slow moving silhouettes (whale, satellite, bird flock, distant train).
- **Interior content:** dark frame geometry, silhouettes of props at frame edges with rim light, small LEDs, light spill, a tiny flame (≤ 16 px tall, palette-cycled).

### 3.2 Weak zones — transform or avoid
Faces and figures up close, readable text/signs, hands, detailed furniture, food, bookshelves with individual books, close-up animals with fur, crowds, vehicle interiors full of detail, big realistic fire.

**Transformation patterns:**
- Detailed interior → *view outward*: interior reduced to a dark frame + 2–3 silhouettes + light spill.
- Character → small silhouette sprite (≤ 24 px) or remove.
- Busy location → same location at night / in fog / from far away.
- Close-up object → move it to the frame edge as a silhouette.

### 3.3 Reject the concept (`status: "reject_concept"`) when
it depends on IP or brands; requires weak-zone content as its core; is inherently high-motion or startling (fireworks, battles, storms with lightning for sleep); or the nearest registry concept is essentially the same scene.

### 3.4 Distinctness
A new concept must differ from existing ones on at least **two** of: viewpoint, setting, primary motion, weather, time of day, soundscape character. "Same station, different planet color" is a duplicate.

---

## 4. Scene design language

### 4.1 Canonical topology
```
EXTERIOR_FAR   sky / space / deep water gradient, stars, far celestial body
EXTERIOR_MID   main subject: planet, horizon band, water, distant lights, moving silhouette
EXTERIOR_NEAR  close parallax band, rain, near particles, fog
GLASS          droplets, faint reflection, condensation (only if the aperture has glass)
INTERIOR       aperture frame, prop silhouettes, LEDs, light spill
POST           vignette, bloom_lite, camera_sway (vehicles only)
```
Use 6–12 layers. Fewer looks empty; more usually looks noisy.

### 4.2 Composition
- Aperture covers **45–70 %** of the frame. Its bbox is not centered perfectly: offset it or balance it with an interior silhouette.
- **One focal element** (planet, moon, lighthouse light, whale path) at roughly a third line, occupying 10–30 % of the aperture.
- Horizon never at exact vertical center.
- **Depth:** at least 3 distinct planes with decreasing contrast and saturation toward the far plane.
- Frame and interior hold the **darkest values**; the brightest value lives inside the aperture near the focal element.

### 4.3 Palette craft
- 4–7 ramps, each 3–7 colors ordered dark → light, total ≤ 32 unique colors.
- **Hue-shift ramps:** shadows drift toward blue/violet, highlights toward warm yellow/cream (unless the scene is intentionally monochrome, e.g. deep sea).
- No pure `#000000` or `#FFFFFF`. The darkest color is a tinted near-black (e.g. `#0b0d1a`), the lightest a tinted off-white.
- One **accent ramp** (warm light, LEDs, city lights) used sparingly, under 5 % of pixels.
- Night and sleep scenes: keep 70 %+ of pixels in the darker half of the value range.
- `dither_strength` 0.2–0.4 for large gradients. Do not dither small shapes.

### 4.4 Pixel craft
- Readable silhouettes by value contrast, not outlines. Use 1 px outlines only where shapes merge.
- Glows = 2–3 stepped concentric rings from the accent ramp, never blur.
- **Slow motion must be stepped and monotonic.** An object moving 0.3 px/frame should jump 1 px every few frames and never oscillate back and forth between two pixels ("pixel shimmer"). Derive the position from phase, then `P.step`.
- Stars/particles: 1 px, occasionally 2×1 or plus-shape for bright ones.
- Scrolling bands: set `tile_w` so the procedural profile wraps invisibly and `cycles` is an integer.

### 4.5 Motion hierarchy by purpose

| | Sleep | Focus | Relax |
|---|---|---|---|
| Primary motion | 1 very slow (≤ 2 cycles/loop) | 1 slow (≤ 4 cycles/loop) | 1–2 moderate |
| Secondary motions | ≤ 2 | 2–3 | 3–4 |
| Micro motions (twinkle, LEDs, particles) | sparse | moderate | rich |
| Scheduled events per loop (shooting star, whale pass) | ≤ 1, soft, long | ≤ 3 | ≤ 5 |
| Camera sway | only for vehicles, ≤ 1 px | ≤ 1 px | ≤ 2 px |
| Overall brightness | dim | medium-dim | medium |
| Forbidden | flashes, lightning, fast blinks (> 1 Hz), high-contrast strobing | fast blinks > 2 Hz | strobing |

Always keep at least one element moving so the scene never looks frozen, and never let everything move at the same rate.

---

## 5. Engine quick reference

> Exact parameter schemas: `lw effects list --json`. Human-readable: `docs/EFFECTS.md`.

```python
from loopwright.engine import Layer, PostEffect, Stack, Blend, SceneCtx, FrameCtx
from loopwright.engine import periodic as P
from loopwright.engine.sprite import Sprite, blit
from loopwright.effects import get_effect as E

# FrameCtx:  frame (0..N-1), n, fps, phase in [0,1), w, h
# SceneCtx:  w, h, fps, n, seed, palette, aperture, sprites, rng(name)
# Palette:   sc.palette.ramp("sky") -> (k,3); .color("sky", i) -> (3,); .shade("sky", t) -> nearest ramp entry

P.osc(phase, k, offset=0.0)            # sin, integer k
P.tri(phase, k, offset=0.0)
P.saw(phase, k, offset=0.0)            # [0,1)
P.scroll(phase, period_px, cycles)     # int offset in [0, period_px)
P.step(value, quantum=1)               # float -> int pixels
P.smooth_loop_noise(phase, key, harmonics=6, rolloff=1.5)   # [-1,1], periodic; curve depends on key only (include sc.seed in the key for per-seed variation)
P.loop_noise_field(sc, key, grid=(68,120), t_slices=48, octaves=3).sample(fc, scale, offset_px)
P.schedule(sc, key, count, duration_frames, min_gap_frames).active(fc) -> [(idx, local_t)]
P.divisors(n)

# Effects: E("<name>")(name="<unique>", stack=Stack.X, blend=Blend.NORMAL, opacity=1.0, **params)
# Library v1: sky_gradient, starfield, celestial_body, silhouette_band, point_lights, particles,
#   rain_streaks, glass_droplets, glass_reflection, fog_band, water_surface, caustics, light_shafts,
#   moving_silhouette, aperture_frame, interior_silhouettes, indicator_leds, light_spill,
#   camera_sway, vignette, bloom_lite
```

Scene entrypoint:
```python
def build(spec, sc: SceneCtx) -> list[Layer | PostEffect]: ...
```
Final palette quantization is automatic. Do not add it yourself.

### 5.1 Local effects (`scene/effects_local.py`)
Write one only when no library effect (or combination) can do the job. Rules:
- Subclass `Layer` or `PostEffect`; do all randomness in `setup` via `sc.rng(self.name)`.
- `draw` returns `(H, W, 4)` float32 in `[0, 1]`, allocated once in `setup` and fully overwritten.
- Vectorize with numpy. Budget: the whole scene ≤ 120 ms/frame. Check `lw check <job> --visual` for timings.
- Reference it in `layers_plan` as `local:<ClassName>`.

```python
import numpy as np
from loopwright.engine import Layer, Stack, SceneCtx, FrameCtx
from loopwright.engine import periodic as P

class AuroraCurtain(Layer):
    def __init__(self, name, stack=Stack.EXTERIOR_FAR, ramp="aurora", bands=3, sway_cycles=1, y=30, height=60):
        self.name, self.stack = name, stack
        self.ramp, self.bands, self.sway_cycles, self.y, self.height = ramp, bands, sway_cycles, y, height

    def setup(self, sc: SceneCtx):
        rng = sc.rng(self.name)
        self.buf = np.zeros((sc.h, sc.w, 4), np.float32)
        self.cols = sc.palette.ramp(self.ramp)
        self.offsets = rng.uniform(0, 1, self.bands)
        self.xs = np.arange(sc.w)

    def draw(self, fc: FrameCtx):
        self.buf[:] = 0.0
        for b, off in enumerate(self.offsets):
            wave = P.osc(self.xs / fc.w, 2 + b) * 6 + P.osc(fc.phase, self.sway_cycles, off) * 4
            top = (self.y + b * 8 + wave).astype(int)
            for step, color in enumerate(self.cols[::-1]):          # stepped vertical falloff
                ys = np.clip(top + step * 4, 0, fc.h - 1)
                self.buf[ys, self.xs, :3] = color
                self.buf[ys, self.xs, 3] = 0.6 - 0.1 * step
        return self.buf
```

---

## 6. Writing `scene.py`

Workflow inside the file:
1. Imports only from `loopwright.*`, `numpy`, and your `effects_local`.
2. `build()` returns layers in stack order, far to near, then post.
3. Names are unique, descriptive, and match `layers_plan`.
4. Cycles are small integers. Coprime cycle counts (3, 4, 5, 7) between layers avoid a mechanical feel.

Common recipes:
- **Vehicle window (train/ship):** `silhouette_band` ×2–3 with increasing `cycles` toward the near plane (e.g. far 1, mid 3, near 8) + `point_lights` attached to the mid band + `camera_sway` 1 px + `glass_reflection`.
- **Space viewport:** `sky_gradient` + `starfield` + `celestial_body` (rotation_cycles 1) + one scheduled `moving_silhouette` + `aperture_frame` + `indicator_leds` + `light_spill` from the planet.
- **Underwater porthole:** deep `sky_gradient` (blue ramp) + `caustics` in the upper exterior + `particles(kind="rise")` for bubbles + `particles(kind="drift")` for plankton with glow + scheduled whale `moving_silhouette` + round aperture with rivets.
- **Rainy window at night:** exterior city `silhouette_band` (static, cycles 0) + `point_lights` flicker + `fog_band` + `rain_streaks` + `glass_droplets` + interior sill silhouette + warm `light_spill`.

---

## 7. Soundscape design (`audio.py`)

### 7.1 Structure — always three tiers
1. **Bed** (continuous foundation, broadband, low-mid): life-support hum, distant ocean, wind, rain wash. Usually `Bed(SynthNoise(...))` with filters and a `SlowLFO`, or a `GranularTexture` of a long recording.
2. **Body** (the place's characteristic texture): train rhythm, hull creaks, water lapping, crackle. `GranularTexture` or `RhythmTrack`.
3. **Detail** (sparse events that make it alive): whale call, relay click, owl, distant horn. `EventTrack` with long `min_gap_s`.

### 7.2 Targets by purpose

| | Sleep | Focus | Relax |
|---|---|---|---|
| `target_lufs` | −21 | −17 | −17 |
| Event rate | ≤ 0.5/min, `min_gap_s` ≥ 60 | ≤ 1.5/min, `min_gap_s` ≥ 25 | ≤ 3/min, `min_gap_s` ≥ 10 |
| Event gain vs bed | −10 to −18 dB | −8 to −14 dB | −6 to −12 dB |
| High-frequency content | roll off above ~8–10 kHz | moderate | moderate |
| Rhythm | only steady and slow (train ≤ 1.2 Hz), no accents that jolt | steady, no melody | gentle, no melody |
| Tonal content | optional very quiet drone | quiet drone OK | drone OK |

### 7.3 Forbidden sounds (all purposes)
Alarms, sirens, phone rings or vibration, notification-like chimes, doorbells, knocking, human voices/speech/whispers, footsteps approaching, dog barks, baby cries, gunshots, sudden thunder cracks, sustained high-pitched whine, melodic loops, any recognizable music.

### 7.4 Asset usage
- Search first: `lw assets search "<words>" --json`. Fetch only if nothing fits: `lw assets fetch "<query>" --tags a,b --limit 5` (CC0 only; fetched assets are pending human approval).
- Every event pool should have **≥ 3 variants**, or use `pitch_semitones=(-1, 1)` and gain ranges so no identical one-shot repeats within 5 minutes.
- Pan events randomly within ±0.6. Keep beds wide (`width` 0.7–0.9, never 1.0 — it fails the mono-compatibility check) and centered.
- Built-in procedural assets always exist (no fetch needed): tags `click`/`relay`/`mechanical`, `drip`/`water`, `bubble`/`underwater`, `creak`/`hull`, `hum`/`machine`/`low`, `wind`/`air`/`gust`, `water`/`lap`/`wave`, `rain`/`wash`, `crackle`/`fire`. With a one-asset pool, give grains/events a pitch range so repeats differ.
- `Reverb` is for event buses (`EventTrack(reverb=…)`), not for beds.

```python
from loopwright.audio import (Mix, Bed, GranularTexture, EventTrack, RhythmTrack,
                              SynthNoise, SynthDrone, LowPass, HighPass, SlowLFO)

def build_audio(spec, ac):
    lib = ac.assets
    return Mix(
        target_lufs=spec.audio.target_lufs,
        tracks=[
            Bed("air", SynthNoise("brown"), filters=[HighPass(30), LowPass(900)],
                gain_db=-6, lfo=SlowLFO(period_s=(40, 90), depth_db=1.5), width=0.8),
            GranularTexture("hull_hum", lib.query(["hum", "machine", "low"], min_duration_s=20),
                            grain_s=(4, 9), overlap=0.5, gain_db=-12, pitch_semitones=(-1, 0), width=0.7),
            EventTrack("relay_clicks", lib.query(["click", "relay", "mechanical"]),
                       rate_per_min=0.6, min_gap_s=45, gain_db=(-30, -24), pan=(-0.5, 0.5),
                       pitch_semitones=(-1, 1), reverb=0.35),
        ],
    )
```

---

## 8. Author workflow (scene_author / scene_reviser)

1. Read `spec.json`, this guide (§2–§9), and `examples/orbital_observatory/`.
2. Run `lw effects list --json`. Pick effects; note exact params.
3. Write `scene/NOTES.md`: a layer table (name, stack, effect, role, cycles, why) and an audio table (tier, track, source, gain, rate). Keep it short.
4. Write `scene/scene.py` (+ `effects_local.py` only if needed).
5. `lw check <job> --visual --json` → fix every failure. Repeat until clean.
6. `lw preview <job>` → **Read** `preview/contact.png`, `preview/motion.png`, `preview/seam.png`. Judge them with the rubric (§10) honestly. Fix the biggest problem first.
7. Maximum **4 preview runs** per call. If still failing, stop and report `status: "blocked"` with the reason.
8. Write `scene/audio.py`; `lw check <job> --audio --json` → fix failures.
9. Self-check (§9), then output `AuthorReport`.

Revision rounds: address **every blocking issue by id**, list them in `addressed_issue_ids`, and add a "Revision N" section to `NOTES.md` explaining each fix in one line. Do not rewrite the whole scene when a targeted fix will do.

---

## 9. Self-check (keys for `AuthorReport.self_check`)

| Key | True only if |
|---|---|
| `checks_visual_pass` | last `lw check --visual` passed |
| `checks_audio_pass` | last `lw check --audio` passed |
| `previews_inspected` | you opened all three preview PNGs after the last visual change |
| `integer_cycles` | every periodic parameter is an integer / helper-derived |
| `no_forbidden_imports` | no `random`, `time`, direct `np.random.*`, I/O, network |
| `palette_only` | no hard-coded colors in scene code |
| `focal_clear` | one focal element is obvious in the contact sheet |
| `motion_matches_purpose` | motion counts respect §4.5 |
| `audio_three_tiers` | bed, body, detail present |
| `no_forbidden_sounds` | nothing from §7.3 |
| `no_ip` | no franchise/brand/real-person references anywhere |

Never set a key to true that you did not verify.

---

## 10. Critic rubric (critic role; authors use it for self-review)

You see only still images. Judge what is visible; infer motion only from `motion.png` and `seam.png`.

Score each 1–10:

| Key | 3 = poor | 7 = good | 10 = excellent |
|---|---|---|---|
| `composition` | centered/cluttered, no focal point, flat depth | clear focal point, 3 planes, balanced aperture | striking, intentional, reads instantly as a place |
| `readability` | shapes merge, noisy at thumbnail size | silhouettes clear at small size | iconic at thumbnail size |
| `palette` | muddy, too many similar values, pure black/white | coherent ramps, clear value structure | beautiful hue-shifted ramps, restrained accent |
| `motion_calm` | many elements change a lot between frames, busy diff map | diff map shows few, localized changes | minimal, graceful, hierarchy obvious |
| `pixel_integrity` | blur, soft edges, jaggy noise, stray pixels, shimmer | crisp, consistent pixel scale | expert pixel craft |
| `concept_fidelity` | doesn't match spec concept/purpose | matches | elevates the concept |
| `atmosphere` | sterile, feels like a tech demo | cozy/immersive | you would leave it on for hours |

Blocking issues (any one → `revise`): visible seam in `seam.png`; broken or empty aperture; unreadable focal subject; pure black/white large areas; blur/anti-aliasing; motion violating purpose (e.g. many moving elements in a sleep scene); text/faces/logos visible; anything startling.

Verdict: `pass` if overall ≥ 7, every score ≥ 5, no blocking issues; `reject` if the concept itself is unworkable (§3.3); otherwise `revise`. Every issue needs a concrete `fix_hint` naming a layer or parameter where possible ("reduce `starfield.density` to ~0.002; stars compete with the planet"). Be strict. A generous critic ships mediocre videos.

---

## 11. Writing the spec (spec_writer)

1. Restate the user prompt as a concept in 1–3 sentences. Decide `purpose` if the prompt doesn't.
2. Apply §3: move weak-zone content to strength zones; reject if necessary.
3. Check neighbors: `lw registry similar "<draft dedup_text>"`. If a neighbor is close, change at least two distinctness axes (§3.4) or reject.
4. Choose aperture shape and bbox (§4.2), palette ramps (§4.3), layer plan (§4.1, §4.5, §6 recipes) using only real effects from the catalog, audio plan with ≥ 3 layers (§7).
5. `seed`: any integer. `duration_hours`: sleep 8 or 10, focus 3 or 8, relax 3 or 8.
6. `dedup_text` exact format:
   `purpose=<...>; viewpoint=<...>; setting=<...>; primary_motion=<...>; weather=<...|none>; time=<...>; soundscape=<...>`
   Use plain, generic words ("orbital station viewport", not poetic titles).
7. Leave `publish` null. Run `lw spec validate jobs/<id>/spec.json` until valid.

---

## 12. Metadata (metadata_writer)

- **Title** (≤ 70 chars preferred, 90 max): `<Evocative scene name> · <N> Hours <Purpose phrase> (Pixel Art Ambience)`.
  Purpose phrases: sleep → "Sleep Ambience" / "Deep Sleep Sounds"; focus → "Deep Focus Ambience" / "Study Ambience"; relax → "Relaxing Ambience".
  Example: `Orbital Observatory Night Shift · 8 Hours Deep Focus Ambience (Pixel Art)`.
- **Description:** 2 short sentences painting the scene; one line "What you'll hear: …" listing 3–4 sound elements; one line of suggested uses; the production note from config; 3–5 hashtags at the end.
- **Tags:** ≤ 15, mix of scene nouns, purpose, format ("pixel art", "ambience", "8 hours").
- **thumbnail_phase:** pick a phase where the focal element and any scheduled event look best in the contact sheet.
- Forbidden: medical/therapeutic claims (cure, treat, heal, therapy, insomnia treatment), "no ads", superlatives like "#1"/"best ever", brand or franchise names, clickbait that misrepresents the scene. No URL in the title (links belong in the description).
- Your plan is checked by the metadata lint M1–M7 (ARCHITECTURE §14.2) before the video is packaged: title ≤ 90 chars with a purpose keyword **and** the rendered hours, no banned claim anywhere, ≤ 15 tags / ≤ 500 characters, the production note verbatim in a non-empty description ≤ 4500 characters. A failing lint stops the release until a human fixes it, so follow the pattern exactly.

---

## 13. Output contracts (final fenced JSON block)

`AuthorReport`:
```json
{
  "status": "ok",
  "files": ["scene/scene.py", "scene/audio.py", "scene/NOTES.md"],
  "layers": 9,
  "local_effects": [],
  "preview_runs": 2,
  "self_check": {"checks_visual_pass": true, "checks_audio_pass": true, "previews_inspected": true,
                 "integer_cycles": true, "no_forbidden_imports": true, "palette_only": true,
                 "focal_clear": true, "motion_matches_purpose": true, "audio_three_tiers": true,
                 "no_forbidden_sounds": true, "no_ip": true},
  "addressed_issue_ids": [],
  "notes": "Planet terminator angle lowered for a clearer focal crescent; satellite pass scheduled once per loop."
}
```

`Critique`:
```json
{
  "scores": {"composition": 7, "readability": 8, "palette": 6, "motion_calm": 8,
             "pixel_integrity": 9, "concept_fidelity": 8, "atmosphere": 6},
  "overall": 7,
  "issues": [
    {"id": "C1-1", "area": "palette", "severity": "minor",
     "description": "Hull ramp and space ramp are too close in value; frame edge blends into sky at top-left.",
     "fix_hint": "Darken hull ramp index 0–1 or lighten sky_gradient top stop."}
  ],
  "verdict": "pass"
}
```

`PublishPlan`: see ARCHITECTURE.md §9 (`title`, `description`, `tags`, `thumbnail_phase`).
`SceneSpec`: see ARCHITECTURE.md §9.

---

## 14. Worked example — golden scene `orbital_observatory` (condensed)

`spec.json` (this is the real file `examples/orbital_observatory/spec.json`):
```json
{
  "spec_version": "1",
  "slug": "orbital-observatory-night-shift",
  "purpose": "focus",
  "concept": "The quiet observation deck of an orbital station during night shift. A huge planet turns slowly beyond the viewport while console lights blink softly in the dark.",
  "viewpoint": "orbital station viewport",
  "setting": "low planetary orbit",
  "time_of_day": "station night",
  "weather": null,
  "mood": ["quiet", "vast", "focused"],
  "duration_hours": 8,
  "seed": 48213,
  "render": {"base_w": 480, "base_h": 270, "scale": 8, "fps": 12, "loop_seconds": 120, "dither_strength": 0.22},
  "aperture": {"shape": "rounded_rect", "bbox": [52, 18, 452, 214], "corner_radius": 18},
  "palette": {
    "name": "night-shift",
    "ramps": {
      "void":         ["#070812", "#0a0c1b", "#0d1024", "#161b3a"],
      "star":         ["#5a6394", "#a9b4de", "#eef0ff"],
      "planet_night": ["#13233a", "#1c3652", "#26506f"],
      "planet_day":   ["#2f6f8f", "#4f9fb0", "#7fc0b8", "#d8e8c4"],
      "city":         ["#c9803a", "#f3c26b", "#fff1c0"],
      "hull":         ["#0a0b12", "#15172a", "#25283f", "#3b3f5c"],
      "led":          ["#1f3b2e", "#3fbf7f", "#b8ffd8"],
      "spill":        ["#0e1626", "#13213a", "#1a2f4b"]
    }
  },
  "layers_plan": [
    {"name": "space", "stack": "EXTERIOR_FAR", "effect": "sky_gradient", "role": "static", "note": "void ramp"},
    {"name": "stars", "stack": "EXTERIOR_FAR", "effect": "starfield", "role": "micro", "note": "twinkle 5 cycles"},
    {"name": "planet", "stack": "EXTERIOR_MID", "effect": "celestial_body", "role": "primary", "note": "rotation 1 cycle, city lights on night side"},
    {"name": "satellite", "stack": "EXTERIOR_MID", "effect": "moving_silhouette", "role": "secondary", "note": "one pass per loop"},
    {"name": "viewport", "stack": "INTERIOR", "effect": "aperture_frame", "role": "static", "note": "rivets"},
    {"name": "console", "stack": "INTERIOR", "effect": "interior_silhouettes", "role": "static", "note": "console edge bottom"},
    {"name": "leds", "stack": "INTERIOR", "effect": "indicator_leds", "role": "secondary", "note": "blink cycles 3,4,6,8"},
    {"name": "planet_glow", "stack": "INTERIOR", "effect": "light_spill", "role": "micro", "note": "from planet"},
    {"name": "vignette", "stack": "POST", "effect": "vignette", "role": "static", "note": "0.3"}
  ],
  "audio": {
    "target_lufs": -17.0,
    "layers": [
      {"name": "air", "kind": "bed", "description": "filtered brown noise life-support air"},
      {"name": "hull_hum", "kind": "texture", "description": "granular low machine hum"},
      {"name": "relay_clicks", "kind": "events", "description": "rare soft mechanical relay clicks"}
    ]
  },
  "dedup_text": "purpose=focus; viewpoint=orbital station viewport; setting=low planetary orbit; primary_motion=slow planet rotation; weather=none; time=station night; soundscape=life support hum and rare relay clicks",
  "publish": null
}
```

`scene/scene.py` (the real file `examples/orbital_observatory/scene/scene.py`):
```python
from loopwright.effects import get_effect as E
from loopwright.engine import SceneCtx, Stack


def build(spec, sc: SceneCtx):
    return [
        E("sky_gradient")(name="space", stack=Stack.EXTERIOR_FAR, ramp="void", stops=[0.0, 1.0]),
        E("starfield")(
            name="stars",
            stack=Stack.EXTERIOR_FAR,
            density=0.0025,
            twinkle_cycles=5,
            ramp="star",
            bright_fraction=0.08,
        ),
        E("celestial_body")(
            name="planet",
            stack=Stack.EXTERIOR_MID,
            center=(336, 256),
            radius=132,
            illumination=0.45,
            texture_scale=0.7,
            city_count=500,
            city_spread=1.6,
            rotation_cycles=1,
            terminator_angle_deg=32,
            ramp_day="planet_day",
            ramp_night="planet_night",
            city_lights=True,
            city_ramp="city",
            atmosphere_rim=True,
        ),
        E("moving_silhouette")(
            name="satellite",
            stack=Stack.EXTERIOR_MID,
            sprite="satellite_small",
            path="line",
            start=(40, 70),
            end=(470, 44),
            schedule_count=1,
            duration_frames=540,
            min_gap_frames=600,
            ramp="star",
            color_index=1,
        ),
        E("aperture_frame")(
            name="viewport", stack=Stack.INTERIOR, thickness=14, ramp="hull", rivets=True
        ),
        E("light_spill")(
            name="planet_glow",
            stack=Stack.INTERIOR,
            source_layer="planet",
            ramp="spill",
            strength=0.9,
            falloff_px=26,
            steps=3,
            inner_px=14,
        ),
        E("interior_silhouettes")(
            name="console",
            stack=Stack.INTERIOR,
            preset="console_edge",
            region=(60, 226, 420, 270),
            ramp="hull",
            color_index=1,
            rim_ramp="planet_night",
            rim_index=2,
        ),
        E("interior_silhouettes")(
            name="seat",
            stack=Stack.INTERIOR,
            preset="seat_back",
            region=(0, 150, 72, 270),
            ramp="hull",
            color_index=0,
            rim_ramp="planet_night",
            rim_index=1,
        ),
        E("indicator_leds")(
            name="leds",
            stack=Stack.INTERIOR,
            count=9,
            region=(96, 236, 260, 250),
            blink_cycles=[3, 4, 6, 8],
            ramp="led",
        ),
        E("vignette")(name="vignette", strength=0.3),
    ]
```
(The example directory is authoritative; the golden-image test renders it. Note `light_spill` is listed before the interior props so they draw on top of the spill, and `inner_px` equals the `aperture_frame` thickness so the bezel keeps its rings.)

---

## 15. Anti-patterns (seen in failed scenes)

- Stars twinkling with independent random speeds → not integer cycles → seam. Use `twinkle_cycles`.
- Particles moving with `speed * frame` → seam at loop boundary. Use phase with integer cycles.
- Moving an object with float coordinates and rounding differently per layer → shimmer.
- Filling the aperture with detail edge to edge → no focal point, noisy thumbnail.
- Ten LEDs blinking fast in a sleep scene → violates calm motion.
- A bright accent color in more than one place → eye doesn't know where to look.
- A single whale call recording triggered every 40 s at identical pitch → obvious repetition.
- Rain bed with lots of energy above 10 kHz → harsh after hours of listening.
- Writing `effects_local.py` for something `particles` or `silhouette_band` already does.
- Declaring `previews_inspected: true` without opening the PNGs.
