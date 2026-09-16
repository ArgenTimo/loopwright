---
name: render-debugging
description: Diagnose and fix Loopwright visual/render problems — loop seams, flicker in static areas, pixel shimmer, frames differing between processes, slow frames, and ffmpeg issues (color shift after upload, concat timestamps, 4:2:0 artifacts). Use when a V-check fails, a preview looks wrong, a golden test diffs, or rendering is slow. Builder-only.
---

## Symptom → cause → fix

| Symptom | Likely cause | Fix |
|---|---|---|
| V6 fails for one layer | time derived from `frame` with non-integer speed, or `phase` wrapped manually | route through `P.*` helpers; ensure φ=1.0 path exercised |
| V6 passes, V7 (seam) fails | two layers individually periodic but one uses a period that is not integer cycles of *N* after fps/loop change; or preview renders N-1 vs 0 from different builds | recheck cycles vs `n`; render seam frames in one worker |
| Flicker in static regions | tiny float differences across frames crossing quantizer/dither thresholds (e.g. a global brightness `osc` applied to everything) | apply modulation only where motion is intended; snap static layers to ramp colors; cache static composite |
| Pixel shimmer on slow movers | position rounded from a float that oscillates, or different rounding per layer | derive position monotonic from phase, `P.step` once, reuse the int |
| Frame differs between processes (V5) | Python `hash()` seeding, unsorted `os.listdir`/`glob`, set iteration, global numpy RNG, fork-inherited state, BLAS threading | `stable_hash`, sort inputs, spawn start method, `OMP_NUM_THREADS=1` in workers, rng only from ctx |
| Golden diff after unrelated change | palette LUT resolution/OKLab conversion changed, compositing order changed | intentional? update golden with note; else bisect with `git bisect run uv run pytest -m golden` |
| Slow frames | per-frame allocations, Python pixel loops, noise field rebuilt in `draw`, LUT rebuilt per frame | profile: `uv run python -m cProfile -s cumtime -m loopwright.cli preview <job>` or `pyinstrument`; move work to `setup` |
| Colors shift after YouTube upload | rgb→yuv conversion used BT.601 matrix on a 4K file (players assume BT.709) | in the scale filter set `out_color_matrix=bt709:out_range=tv` and tag output `-colorspace bt709 -color_primaries bt709 -color_trc bt709` |
| Concat demuxer warnings / A/V drift | loop clip without closed GOP or with B-frame edit list offsets | `-flags +cgop`, fixed `-g`, `-bf 0` if warnings persist; verify with `ffprobe -show_packets` that pts start at 0 |
| Colored pixel edges blurred | upscale factor odd or not integer; scaler not `neighbor` | integer even scale (8/12), `flags=neighbor`, scale before `format=yuv420p` |

## Tools
- `uv run lw preview <job>` → contact / motion / seam sheets.
- Quick seam probe in Python: render frames N-1 and 0 in the same process, `np.abs(a-b).mean()`
  vs median of consecutive diffs.
- Per-layer isolation: build a scene with a single layer to find the offender.
- `ffprobe -v error -show_streams -show_format render/final.mp4` for codec/color tags and duration.
- Hand visuals to the `render-critic` agent for an independent read.
