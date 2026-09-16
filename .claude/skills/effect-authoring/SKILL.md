---
name: effect-authoring
description: Checklist and template for adding or changing a Loopwright library effect (Layer or PostEffect) — registration, pydantic params with IntCycles/DivisorFrames/RampName, loop closure, purity, vectorized performance, example param sets for contract tests, docs regeneration. Use whenever touching src/loopwright/effects/. Builder-only.
---

## Checklist
1. Pick the smallest effect that fills a real gap (see ARCHITECTURE §7.7 table). Composition of
   existing effects beats a new one.
2. Params: every periodic quantity is `IntCycles`; every lifetime is `DivisorFrames`; colors only
   via `RampName`; regions via `BBox`. Give each field a `description` — it is what the runtime LLM
   reads in `lw effects list --json`.
3. `EXAMPLES: ClassVar[list[dict]]` — 2–3 meaningful param sets. Contract tests use them in
   addition to defaults and random valid sets.
4. `setup`: all randomness (`sc.rng(self.name)`), all precomputation (masks, sprite rasters,
   noise fields, index grids), all buffers.
5. `draw`: overwrite the preallocated buffer fully, derive everything from `fc.phase`/`fc.frame`.
6. Run contract tests: `uv run pytest tests/effects -k <name>`.
7. `uv run lw effects doc`, commit both code and `docs/EFFECTS.md`.
8. New effect name or param changes → `api-contract-sync`.

## Template
```python
@register_effect(
    name="fog_band",
    stacks={Stack.EXTERIOR_MID, Stack.EXTERIOR_NEAR},
    tags={"weather", "fog"},
    summary="Periodic drifting fog band from a looped noise field.",
)
class FogBand(Layer):
    class Params(EffectParams):
        y_range: tuple[int, int] = Field(
            (150, 230), description="Top and bottom row of the band, base px."
        )
        density: confloat(ge=0, le=1) = Field(0.5, description="Max opacity inside the band.")
        drift_cycles: IntCycles = Field(1, description="Horizontal drift cycles per loop.")
        ramp: RampName = Field(
            "fog", description="Palette ramp; brighter entries used for denser fog."
        )

    EXAMPLES = [{"density": 0.35, "drift_cycles": 1}, {"y_range": (60, 120), "drift_cycles": 2}]

    def setup(self, sc: SceneCtx) -> None:
        p = self.params
        self.field = P.loop_noise_field(sc, self.name, grid=(34, 60), t_slices=48, octaves=3)
        self.buf = np.zeros((sc.h, sc.w, 4), np.float32)
        y0, y1 = p.y_range
        prof = np.zeros(sc.h, np.float32)
        prof[y0:y1] = np.sin(np.linspace(0, np.pi, y1 - y0))
        self.vprof = prof[:, None]
        self.cols = sc.palette.ramp(p.ramp)

    def draw(self, fc: FrameCtx) -> np.ndarray:
        p = self.params
        dx = P.scroll(fc.phase, fc.w, p.drift_cycles)
        n = self.field.sample(fc, scale=1.0, offset_px=(dx, 0))  # (H,W) in [0,1]
        a = np.clip(n * self.vprof * p.density, 0, 1)
        idx = np.minimum((a * len(self.cols)).astype(np.int32), len(self.cols) - 1)
        self.buf[..., :3] = self.cols[idx]  # ramp entries, no interpolation
        self.buf[..., 3] = a
        return self.buf
```

## Closure pitfalls (these fail V6/V7)
- `x = speed * fc.frame` → use `P.scroll(fc.phase, period, cycles)`.
- Per-particle random speeds → random **integer** cycles per particle (`rng.integers(1, 4)`).
- Twinkle with `rng.uniform` frequencies → integer harmonics via `P.osc(phase, k, offset)`.
- Lifetimes not dividing N → `DivisorFrames`, stagger by deterministic offsets.
- Noise sampled at `phase * t_slices` without wrap interpolation between last and first slice.

## Performance rules
- Budget per effect ≈ 5–20 ms at 480×270; `cost_ms` is measured by the perf test.
- No Python loops over pixels; loops over ≤ a few dozen objects are fine; vectorize particles.
- Fancy indexing into ramp arrays instead of per-pixel color math.
- Avoid float64 in hot paths; keep float32.
- Workers run single-threaded BLAS (`OMP_NUM_THREADS=1`) — don't rely on numpy multithreading.
