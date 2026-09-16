---
name: testing-policy
description: What and how to test in Loopwright — test tiers and markers, invariant-driven contract tests, property-based tests for periodic math and palettes, golden image protocol, determinism across processes, performance tests that don't flake, fakes over mocks, and the rule that tests are never weakened to go green. Use when writing, reviewing or fixing tests. Builder-only.
---

## Tiers
| Marker | Content | Runs |
|---|---|---|
| (none) | unit, contract, property tests — seconds | Stop hook, every slice |
| `slow` | renders, long audio, end-to-end pipeline with fakes | milestone close, before big commits |
| `golden` | image regression of golden scene keyframes | with `slow` |
| `perf` | budgets (draw ms/frame, LUT build, audio RT factor) | with `slow` |
| `external` | real `claude` CLI, YouTube, Freesound | only with `LW_EXTERNAL=1` |

Fast tier target: under 60 s total. A fast test that takes > 2 s is probably `slow`.

## Test what the system promises
The invariants (ARCHITECTURE §6) and the check thresholds (§8.5, §12) are the requirements.
Every one has a test that would fail if it broke. Prefer one parametrized contract test over many
hand-written copies (effects, audio tracks, periodic helpers).

## Property-based (hypothesis)
Natural fits here:
- `P.*` helpers: for any integer cycles and phase grid, value at φ=0 equals value at φ=1.0;
  non-integer cycles raise.
- `P.scroll`: output always in `[0, period)` and integer.
- Quantizer: output colors ⊆ palette for any input image; identical input → identical output.
- Schedules: events never overlap `min_gap`, always inside the loop.
- SceneSpec validators: valid combos accepted, invalid rejected (render cfg arithmetic).
Keep a shrunk failing example as an explicit regression test. Set `max_examples` so the fast
tier stays fast.

## Golden images
- Exact byte comparison of quantized PNG keyframes. Tolerance-based goldens hide bugs.
- Update only with `uv run pytest -m golden --update-golden` and a commit message stating what
  visual change was intended.

## Determinism
- Cross-process: render a frame in two `spawn`ed processes, compare bytes.
- Audio: hash of first N seconds; block-size invariance.

## Performance tests without flakes
- Measure median of several runs; assert against budget × 1.5 margin; record actual numbers in the
  test output. Never compare against a previous run's timing.

## Fakes over mocks
External systems get fakes with real state and fault injection (see `external-integrations`).
Don't assert call sequences; assert outcomes (files written, state transitions, DB rows).

## Never
- Never weaken an assertion, widen a tolerance, add `skip`/`xfail`, or delete a test to get green
  without writing why in the commit message.
- Never write a test by reading the implementation back (`assert f(x) == f(x)` in disguise). Ask:
  would this fail if the behaviour broke?
- Never retry a flaky test until green — nondeterminism here is usually an invariant bug
  (`render-debugging`).
