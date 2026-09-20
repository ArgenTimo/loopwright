"""Visual checks V1–V14 (ARCHITECTURE §12) producing ``reports/check.json``.

Prerequisites form a chain: V1 (spec) → V2 (static scan, before any scene code is imported) →
V3 (build). A failed prerequisite never crashes the run: dependent checks are reported as failed
with ``value="skipped"`` and a ``fix_hint`` naming what to fix first. Every frame needed by more
than one check is rendered once and cached; all sampling is evenly spaced and deterministic.
"""

from __future__ import annotations

import inspect
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from loopwright.checks import contracts
from loopwright.checks.report import current_git_sha, job_id_of, write_report
from loopwright.checks.static import Violation, scan_scene_files
from loopwright.config import Config
from loopwright.engine.compositor import Scene
from loopwright.engine.layer import PostEffect, SceneItem
from loopwright.engine.palette import MAX_COLORS, luminance
from loopwright.engine.scene_loader import build_scene
from loopwright.engine.source import SceneSource
from loopwright.schema.reports import CheckItem, CheckReport
from loopwright.schema.spec import SceneSpec, validate_spec_file

U8 = NDArray[np.uint8]
F32 = NDArray[np.float32]

CHECK_NAMES: dict[str, str] = {
    "V1": "spec valid",
    "V2": "static safety",
    "V3": "build",
    "V4": "local effects",
    "V5": "determinism",
    "V6": "closure",
    "V7": "seam",
    "V8": "motion calm",
    "V9": "photosensitivity",
    "V10": "palette",
    "V11": "degenerate frames",
    "V12": "focal readability",
    "V13": "performance",
    "V14": "sandbox",
}

#: Sampling constants (§12): 64 consecutive-frame pairs for seam/motion, 16 frames for palette /
#: degenerate checks, 16 half-second windows for photosensitivity.
PAIRS = 64
SAMPLES = 16
WINDOWS = 16
DETERMINISM_FRAME = 137
PERF_FRAMES = 12
MIN_LAYERS = 3
LUM_CHANGE = 0.2  # per-pixel luminance change counted by V9
FLASH_DELTA = 0.1  # mean-luminance change counted as a flash transition by V9
FLASHES_PER_S_MAX = 3.0
DEGENERATE_STD = 0.01
DEGENERATE_TOP_FRAC = 0.9
THUMB_W, THUMB_H, BLOCK = 320, 180, 8

_PREREQ_LADDER: tuple[str, ...] = ("V1", "V2", "V3")


def visual_check_ids() -> list[str]:
    return list(CHECK_NAMES)


def sample_indices(n: int, k: int) -> list[int]:
    """``k`` evenly spaced frame indices in ``[0, n)`` (fewer if ``n < k``), sorted, unique."""
    return sorted({(i * n) // k for i in range(k)})


# ------------------------------------------------------------------------------------ result
@dataclass
class _Res:
    passed: bool
    value: float | int | str | None = None
    threshold: float | int | str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    fix_hint: str | None = None
    warning: bool = False


def _skipped(prereq: str, reason: str | None) -> _Res:
    hint = f"prerequisite {prereq} ({CHECK_NAMES[prereq]}) failed; fix it first"
    if reason:
        hint += f": {reason}"
    return _Res(False, value="skipped", details={"prerequisite": prereq}, fix_hint=hint)


def _crashed(exc: BaseException) -> _Res:
    tb = traceback.format_exception(exc)[-6:]
    return _Res(
        False,
        value="error",
        details={"error": f"{type(exc).__name__}: {exc}", "traceback": "".join(tb)},
        fix_hint=f"check raised {type(exc).__name__}: {exc}",
    )


# ------------------------------------------------------------------------------------ runner
class _Runner:
    def __init__(self, job_dir: Path, cfg: Config) -> None:
        self.job_dir = Path(job_dir).resolve()
        self.scene_dir = self.job_dir / "scene"
        self.cfg = cfg
        self.spec: SceneSpec | None = None
        self.scene: Scene | None = None
        self.violations: list[Violation] = []
        self._prereq: dict[str, _Res] = {}
        self._frames: dict[int, U8] = {}
        self._lum: dict[int, F32] = {}

    # -- prerequisites (memoized; run even when their ids are not requested) -------------
    def prereq(self, cid: str) -> _Res:
        if cid not in self._prereq:
            fn = {"V1": self.v1, "V2": self.v2, "V3": self.v3}[cid]
            try:
                self._prereq[cid] = fn()
            except Exception as exc:
                self._prereq[cid] = _crashed(exc)
        return self._prereq[cid]

    def failed_prereq(self, cid: str) -> _Res | None:
        """First failed prerequisite of ``cid`` as a skipped result (None when all pass)."""
        if cid == "V14":
            needed: tuple[str, ...] = ()
        elif cid in _PREREQ_LADDER:
            needed = _PREREQ_LADDER[: _PREREQ_LADDER.index(cid)]
        else:
            needed = _PREREQ_LADDER
        for p in needed:
            r = self.prereq(p)
            if not r.passed:
                reason = r.fix_hint if r.value == "error" else None
                return _skipped(p, reason)
        return None

    # -- frame cache --------------------------------------------------------------------
    def frame(self, i: int) -> U8:
        assert self.scene is not None
        i = int(i) % self.scene.n
        f = self._frames.get(i)
        if f is None:
            f = self.scene.frame(i)
            self._frames[i] = f
        return f

    def lum(self, i: int) -> F32:
        assert self.scene is not None
        i = int(i) % self.scene.n
        y = self._lum.get(i)
        if y is None:
            y = luminance(self.frame(i).astype(np.float32) / np.float32(255.0))
            self._lum[i] = y
        return y

    def pair_starts(self) -> list[int]:
        assert self.scene is not None
        return sample_indices(self.scene.n, PAIRS)

    def pair_diffs(self) -> list[float]:
        """Mean abs luminance difference for the 64 sampled consecutive pairs."""
        return [float(np.abs(self.lum(t + 1) - self.lum(t)).mean()) for t in self.pair_starts()]

    # -- V1 spec -------------------------------------------------------------------------
    def v1(self) -> _Res:
        path = self.job_dir / "spec.json"
        if not path.is_file():
            return _Res(
                False,
                value=0,
                threshold=0,
                details={"errors": [f"{path} missing"]},
                fix_hint="write spec.json first (lw spec validate <path>)",
            )
        spec, errors = validate_spec_file(path)
        if spec is None:
            return _Res(
                False,
                value=len(errors),
                threshold=0,
                details={"errors": errors},
                fix_hint=f"fix {len(errors)} spec error(s): {errors[0]}",
            )
        self.spec = spec
        return _Res(
            True,
            value=0,
            threshold=0,
            details={"slug": spec.slug, "n": spec.n, "purpose": spec.purpose},
        )

    # -- V2 static scan -----------------------------------------------------------------
    def v2(self) -> _Res:
        if not (self.scene_dir / "scene.py").is_file():
            return _Res(
                False,
                value="missing",
                threshold=0,
                details={"violations": []},
                fix_hint=f"{self.scene_dir / 'scene.py'} does not exist",
            )
        self.violations = scan_scene_files(self.scene_dir)
        det = {
            "violations": [
                {"file": v.file, "line": v.line, "rule": v.rule, "message": v.message}
                for v in self.violations
            ]
        }
        if self.violations:
            first = self.violations[0]
            return _Res(
                False,
                value=len(self.violations),
                threshold=0,
                details=det,
                fix_hint=f"remove forbidden code: {first.file}:{first.line} {first.message}",
            )
        return _Res(True, value=0, threshold=0, details=det)

    # -- V3 build ------------------------------------------------------------------------
    def v3(self) -> _Res:
        assert self.spec is not None
        try:
            scene = build_scene(self.spec, self.scene_dir)
        except Exception as exc:
            tb = "".join(traceback.format_exception(exc)[-4:])
            return _Res(
                False,
                value="error",
                threshold=MIN_LAYERS,
                details={"error": f"{type(exc).__name__}: {exc}", "traceback": tb},
                fix_hint=f"build()/setup() raised {type(exc).__name__}: {exc}",
            )
        self.scene = scene
        n_layers = len(scene.layers)
        det = {
            "layers": [{"name": ly.name, "stack": ly.stack.name} for ly in scene.layers],
            "posts": [pe.name for pe in scene.posts],
        }
        if n_layers < MIN_LAYERS:
            return _Res(
                False,
                value=n_layers,
                threshold=MIN_LAYERS,
                details=det,
                fix_hint=f"build() returned {n_layers} layer(s); need at least {MIN_LAYERS}",
            )
        return _Res(True, value=n_layers, threshold=MIN_LAYERS, details=det)

    # -- V4 local effects ---------------------------------------------------------------
    def local_items(self) -> dict[str, SceneItem]:
        """First instance per ``effects_local.py`` class present in the built scene."""
        assert self.scene is not None
        target = (self.scene_dir / "effects_local.py").resolve()
        out: dict[str, SceneItem] = {}
        for it in self.scene.items:
            cls = type(it)
            if cls.__name__ in out:
                continue
            try:
                src = inspect.getsourcefile(cls)
            except TypeError:
                src = None
            is_local = (src is not None and Path(src).resolve() == target) or (
                cls.__module__ == "effects_local"
            )
            if is_local:
                out[cls.__name__] = it
        return out

    def v4(self) -> _Res:
        assert self.scene is not None and self.spec is not None
        if not (self.scene_dir / "effects_local.py").is_file():
            return _Res(True, value="none", threshold=0, details={"classes": {}})
        items = self.local_items()
        sc = self.scene.sc
        dither = self.spec.render.dither_strength
        budget = self.cfg.render.draw_budget_ms
        classes: dict[str, Any] = {}
        failing: list[str] = []
        for cname, it in items.items():
            shape = contracts.check_shape(it, sc)
            purity = contracts.check_purity(it, sc)
            closure = contracts.check_closure(it, sc, dither)
            perf = contracts.check_perf(it, sc, frames=PERF_FRAMES)
            perf_ok = float(perf.value or 0.0) <= budget
            res: dict[str, Any] = {
                "kind": "post" if isinstance(it, PostEffect) else "layer",
                "instance": it.name,
                "shape": {"passed": shape.passed, **(shape.details or {})},
                "purity": {"passed": purity.passed, "max_diff": purity.value},
                "closure": {"passed": closure.passed, "pixels_differ": closure.value},
                "perf": {"passed": perf_ok, "median_ms": round(float(perf.value or 0.0), 3)},
            }
            classes[cname] = res
            failed = [k for k in ("shape", "purity", "closure", "perf") if not res[k]["passed"]]
            if failed:
                failing.append(f"{cname} ({', '.join(failed)})")
        det = {"classes": classes, "unused_file": not items}
        if failing:
            return _Res(
                False,
                value=len(failing),
                threshold=0,
                details=det,
                fix_hint="local effect contract failures: " + "; ".join(failing),
            )
        return _Res(True, value=len(classes), threshold=0, details=det)

    # -- V5 determinism -----------------------------------------------------------------
    def v5(self) -> _Res:
        assert self.scene is not None
        f = DETERMINISM_FRAME % self.scene.n
        r = contracts.check_determinism(SceneSource.job(self.job_dir), frames=(f,), processes=2)
        det = {"frame": f, "processes": 2}
        if not r.passed:
            return _Res(
                False,
                value=0,
                threshold=1,
                details=det,
                fix_hint="frame differs between processes: all randomness must come from "
                "sc.rng(name) in setup(); no random/np.random/hash()/time (I3)",
            )
        return _Res(True, value=1, threshold=1, details=det)

    # -- V6 closure ---------------------------------------------------------------------
    def v6(self) -> _Res:
        assert self.scene is not None and self.spec is not None
        res = contracts.scene_layer_closure(self.scene, self.spec.render.dither_strength)
        per = {name: int(r.value or 0) for name, r in res.items()}
        bad = [name for name, r in res.items() if not r.passed]
        det = {"pixels_differ": per}
        if bad:
            return _Res(
                False,
                value=len(bad),
                threshold=0,
                details=det,
                fix_hint="draw(phase=0) != draw(phase=1.0) for: "
                + ", ".join(f"{b} ({per[b]} px)" for b in bad)
                + "; use integer cycles (P.osc/P.scroll/P.saw) for every time-varying value",
            )
        return _Res(True, value=0, threshold=0, details=det)

    # -- V7 seam ------------------------------------------------------------------------
    def v7(self) -> _Res:
        assert self.scene is not None
        n = self.scene.n
        diffs = self.pair_diffs()
        median = float(np.median(diffs))
        largest = float(np.max(diffs)) if len(diffs) else 0.0
        seam = float(np.abs(self.lum(0) - self.lum(n - 1)).mean())
        thr = self.cfg.checks.seam_ratio_max
        det = {
            "seam_diff": seam,
            "median_pair_diff": median,
            "max_pair_diff": largest,
            "pairs": len(diffs),
        }
        # Sparse motion (a few twinkling pixels per frame) makes consecutive diffs a small set
        # of discrete values, so the seam is also accepted when it is no larger than the largest
        # consecutive step seen elsewhere in the loop (D-013).
        if median <= 0.0:
            ok = seam <= largest
            value: float | str = (
                0.0 if seam <= 0.0 else ("inf" if not ok else seam / max(largest, 1e-12))
            )
        else:
            ratio = seam / median
            ok = ratio <= thr or seam <= largest
            value = ratio
        if not ok:
            return _Res(
                False,
                value=value,
                threshold=thr,
                details=det,
                fix_hint=f"loop seam: |frame N-1 - frame 0| = {seam:.3g} vs median consecutive "
                f"{median:.3g} (max {largest:.3g}); some layer does not close (check V6 and "
                "non-integer cycles)",
            )
        return _Res(True, value=value, threshold=thr, details=det)

    # -- V8 motion calm -----------------------------------------------------------------
    def v8(self) -> _Res:
        assert self.spec is not None
        diffs = self.pair_diffs()
        value = float(np.mean(diffs))
        purpose = self.spec.purpose
        lo, hi = self.cfg.checks.motion_band.get(purpose, (0.0, 0.0))
        det: dict[str, Any] = {
            "purpose": purpose,
            "pairs": len(diffs),
            "max_pair_diff": float(np.max(diffs)),
        }
        if lo == 0.0 and hi == 0.0:
            return _Res(True, value=value, threshold="uncalibrated", details=det, warning=True)
        det["band"] = [lo, hi]
        if not (lo <= value <= hi):
            side = "too static" if value < lo else "too busy"
            return _Res(
                False,
                value=value,
                threshold=f"[{lo}, {hi}]",
                details=det,
                fix_hint=f"scene is {side} for purpose {purpose!r}: mean luminance change "
                f"{value:.4f} outside [{lo}, {hi}]",
            )
        return _Res(True, value=value, threshold=f"[{lo}, {hi}]", details=det)

    # -- V9 photosensitivity ------------------------------------------------------------
    def v9(self) -> _Res:
        assert self.scene is not None
        n, fps = self.scene.n, self.scene.sc.fps
        win = max(2, fps // 2)  # frames in a 0.5 s window
        thr = self.cfg.checks.photosens_pixel_frac
        max_frac, max_flashes = 0.0, 0.0
        worst_frac_at, worst_flash_at = 0, 0
        for start in sample_indices(n, WINDOWS):
            lums = [self.lum(start + k) for k in range(win)]
            means = [float(y.mean()) for y in lums]
            prev_sign = 0
            flashes = 0
            for k in range(1, win):
                frac = float((np.abs(lums[k] - lums[k - 1]) > LUM_CHANGE).mean())
                if frac > max_frac:
                    max_frac, worst_frac_at = frac, start + k
                d = means[k] - means[k - 1]
                if abs(d) > FLASH_DELTA:
                    sign = 1 if d > 0 else -1
                    if prev_sign and sign != prev_sign:
                        flashes += 1
                    prev_sign = sign
            per_s = flashes / (win / fps)
            if per_s > max_flashes:
                max_flashes, worst_flash_at = per_s, start
        det = {
            "max_pixel_frac": max_frac,
            "max_pixel_frac_frame": worst_frac_at,
            "max_flashes_per_s": max_flashes,
            "max_flashes_window_start": worst_flash_at,
            "window_frames": win,
            "windows": WINDOWS,
        }
        problems: list[str] = []
        if max_frac > thr:
            problems.append(
                f"{max_frac:.1%} of pixels change luminance by > {LUM_CHANGE} at frame "
                f"{worst_frac_at} (max {thr:.1%})"
            )
        if max_flashes > FLASHES_PER_S_MAX:
            problems.append(
                f"{max_flashes:.1f} flashes/s around frame {worst_flash_at} "
                f"(max {FLASHES_PER_S_MAX:g})"
            )
        if problems:
            return _Res(
                False,
                value=max_frac,
                threshold=thr,
                details=det,
                fix_hint="; ".join(problems) + "; slow down or soften large brightness changes",
            )
        return _Res(True, value=max_frac, threshold=thr, details=det)

    # -- V10 palette --------------------------------------------------------------------
    def v10(self) -> _Res:
        assert self.scene is not None
        pal = self.scene.sc.palette
        frames = sample_indices(self.scene.n, SAMPLES)
        non_palette: list[int] = []
        colors: set[tuple[int, int, int]] = set()
        for f in frames:
            img = self.frame(f)
            if not pal.is_palette_only(img):
                non_palette.append(f)
            uniq = np.unique(img.reshape(-1, 3), axis=0)
            colors.update((int(r), int(g), int(b)) for r, g, b in uniq)
        det = {"unique_colors": len(colors), "non_palette_frames": non_palette, "frames": frames}
        if non_palette or len(colors) > MAX_COLORS:
            hint = []
            if non_palette:
                hint.append(f"frames {non_palette} contain non-palette colors")
            if len(colors) > MAX_COLORS:
                hint.append(f"{len(colors)} unique colors > {MAX_COLORS}")
            return _Res(
                False,
                value=len(colors),
                threshold=MAX_COLORS,
                details=det,
                fix_hint="; ".join(hint) + " (the quantizer is bypassed or the palette is broken)",
            )
        return _Res(True, value=len(colors), threshold=MAX_COLORS, details=det)

    # -- V11 degenerate frames ------------------------------------------------------------
    def v11(self) -> _Res:
        assert self.scene is not None
        frames = sample_indices(self.scene.n, SAMPLES)
        per: list[dict[str, Any]] = []
        bad: list[str] = []
        for f in frames:
            img = self.frame(f)
            std = float(self.lum(f).std())
            _, counts = np.unique(img.reshape(-1, 3), axis=0, return_counts=True)
            top = float(counts.max() / counts.sum())
            per.append({"frame": f, "lum_std": round(std, 5), "top_color_frac": round(top, 4)})
            if std < DEGENERATE_STD:
                bad.append(f"frame {f}: luminance std {std:.4f} < {DEGENERATE_STD}")
            elif top > DEGENERATE_TOP_FRAC:
                bad.append(f"frame {f}: {top:.1%} single color > {DEGENERATE_TOP_FRAC:.0%}")
        det = {
            "frames": per,
            "min_lum_std": min(p["lum_std"] for p in per),
            "max_top_color_frac": max(p["top_color_frac"] for p in per),
        }
        thr = f"std>={DEGENERATE_STD}, top<={DEGENERATE_TOP_FRAC}"
        if bad:
            return _Res(
                False,
                value=len(bad),
                threshold=thr,
                details=det,
                fix_hint="degenerate frames: " + "; ".join(bad[:3]),
            )
        return _Res(True, value=0, threshold=thr, details=det)

    # -- V12 focal readability (warning only) ---------------------------------------------
    def v12(self) -> _Res:
        y = self.lum(0)
        h, w = y.shape
        if w > THUMB_W or h > THUMB_H:
            ys = (np.arange(THUMB_H) * h) // THUMB_H
            xs = (np.arange(THUMB_W) * w) // THUMB_W
            y = y[ys[:, None], xs[None, :]]
        h, w = y.shape
        bh, bw = h // BLOCK, w // BLOCK
        blocks = y[: bh * BLOCK, : bw * BLOCK].reshape(bh, BLOCK, bw, BLOCK)
        stds = blocks.std(axis=(1, 3))
        value = float(stds.max())
        by, bx = np.unravel_index(int(np.argmax(stds)), stds.shape)
        thr_cfg = float(getattr(self.cfg.checks, "focal_min_contrast", 0.0) or 0.0)
        det = {
            "thumb_size": [w, h],
            "max_block_std": value,
            "max_block_xy": [int(bx) * BLOCK, int(by) * BLOCK],
            "mean_block_std": float(stds.mean()),
        }
        if thr_cfg <= 0.0:
            return _Res(True, value=value, threshold="uncalibrated", details=det, warning=True)
        if value < thr_cfg:
            return _Res(
                True,
                value=value,
                threshold=thr_cfg,
                details=det,
                warning=True,
                fix_hint=f"no high-contrast focal region at thumbnail scale (max block std "
                f"{value:.3f} < {thr_cfg}); add a bright/dark focal element",
            )
        return _Res(True, value=value, threshold=thr_cfg, details=det)

    # -- V13 performance ------------------------------------------------------------------
    def v13(self) -> _Res:
        assert self.scene is not None
        budget = self.cfg.render.draw_budget_ms
        mean_ms = contracts.scene_draw_ms(self.scene, frames=PERF_FRAMES)
        per_item: dict[str, float] = {}
        for it in self.scene.items:
            r = contracts.check_perf(it, self.scene.sc, frames=PERF_FRAMES, warmup=1)
            per_item[it.name] = round(float(r.value or 0.0), 3)
        slowest = sorted(per_item.items(), key=lambda kv: -kv[1])[:3]
        det = {
            "mean_ms": round(mean_ms, 3),
            "frames": PERF_FRAMES,
            "base_size": [self.scene.sc.w, self.scene.sc.h],
            "per_item_median_ms": per_item,
        }
        if mean_ms > budget:
            return _Res(
                False,
                value=round(mean_ms, 3),
                threshold=budget,
                details=det,
                fix_hint=f"mean draw {mean_ms:.1f} ms > budget {budget:g} ms; slowest: "
                + ", ".join(f"{n} {ms:.1f} ms" for n, ms in slowest)
                + "; vectorize with numpy and precompute in setup()",
            )
        return _Res(True, value=round(mean_ms, 3), threshold=budget, details=det)

    # -- V14 sandbox ----------------------------------------------------------------------
    def v14(self) -> _Res:
        return _Res(
            True,
            value="not_checked",
            threshold="only jobs/<id>/ and assets/audio/ changed",
            details={"note": "path verification is done by the pipeline after each LLM call"},
        )

    # -- dispatch -------------------------------------------------------------------------
    def run_one(self, cid: str) -> _Res:
        if cid in _PREREQ_LADDER:
            blocked = self.failed_prereq(cid)
            return blocked if blocked is not None else self.prereq(cid)
        blocked = self.failed_prereq(cid)
        if blocked is not None:
            return blocked
        fn: Callable[[], _Res] = getattr(self, cid.lower())
        try:
            return fn()
        except Exception as exc:
            return _crashed(exc)


def run_visual_checks(
    job_dir: Path,
    cfg: Config,
    *,
    ids: set[str] | None = None,
    write: bool = True,
) -> CheckReport:
    """Run the visual checks for a job workspace and (optionally) write ``reports/check.json``."""
    wanted = [cid for cid in CHECK_NAMES if ids is None or cid in ids]
    unknown = set(ids or ()) - set(CHECK_NAMES)
    if unknown:
        raise ValueError(f"unknown check ids: {sorted(unknown)}")
    runner = _Runner(job_dir, cfg)
    items: list[CheckItem] = []
    for cid in wanted:
        t0 = time.perf_counter()
        res = runner.run_one(cid)
        items.append(
            CheckItem(
                id=cid,
                name=CHECK_NAMES[cid],
                passed=res.passed,
                warning=res.warning,
                value=res.value,
                threshold=res.threshold,
                details=res.details,
                fix_hint=res.fix_hint,
                duration_s=round(time.perf_counter() - t0, 4),
            )
        )
    report = CheckReport.build(
        "visual", items, job_id=job_id_of(job_dir), git_sha=current_git_sha()
    )
    if write:
        write_report(job_dir, report)
    return report


__all__ = ["CHECK_NAMES", "run_visual_checks", "sample_indices", "visual_check_ids"]
