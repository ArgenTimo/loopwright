"""M3 DoD evidence: render N hours of the golden soundscape streaming to FLAC in THIS process and
report peak RSS, realtime factor, ffmpeg ebur128 verification and the full-file §8.5 QC.

Usage: uv run python scripts/render_golden_audio.py --hours 8 --out /path/audio.flac
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from loopwright.config import load_config
from loopwright.pipeline.audio_render import render_job_audio

GOLDEN = Path(__file__).resolve().parents[1] / "examples" / "orbital_observatory"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    last = [-1]

    def progress(stage: str, i: int, n: int) -> None:
        pct = int(100 * i / max(n, 1))
        if pct // 10 != last[0]:
            last[0] = pct // 10
            print(f"{stage} {i}/{n} ({pct}%)", flush=True)

    s = render_job_audio(
        GOLDEN, load_config(), a.hours * 3600, a.out, progress=progress, final=True
    )
    print(json.dumps(s, indent=2, default=str))


if __name__ == "__main__":
    main()
