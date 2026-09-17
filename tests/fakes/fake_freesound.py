"""Fake Freesound transport implementing ``HttpLike`` with real state and fault injection.

Scenarios are queued per URL prefix: each ``get`` pops the next scripted response for the
matching route (the last one repeats). Preview bodies are synthesised WAV files so the full
fetch path (download → convert → normalise → manifest) runs without the network.
"""

from __future__ import annotations

import io
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "freesound"

Headers = dict[str, str]
Response = tuple[int, Headers, bytes]


def fixture_bytes(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def synth_wav(seconds: float = 1.0, sr: int = 44100, hz: float = 440.0, seed: int = 0) -> bytes:
    """A small stereo WAV (decaying tone + noise) standing in for a Freesound preview."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    tone = 0.3 * np.sin(2 * np.pi * hz * t) * np.exp(-t / (seconds / 3))
    noise = 0.05 * rng.standard_normal(n)
    mono = tone + noise
    stereo = np.stack([mono, 0.8 * mono], axis=1)
    buf = io.BytesIO()
    sf.write(buf, stereo.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@dataclass
class FakeFreesoundHttp:
    """Route → queue of responses. Records every request (method shape only, never bodies)."""

    routes: dict[str, deque[Response]] = field(default_factory=dict)
    calls: list[tuple[str, dict[str, str] | None, Headers | None]] = field(default_factory=list)

    def queue(self, prefix: str, *responses: Response) -> None:
        self.routes.setdefault(prefix, deque()).extend(responses)

    def get(self, url: str, params: dict[str, str] | None, headers: Headers | None) -> Response:
        self.calls.append(
            (url, dict(params) if params else None, dict(headers) if headers else None)
        )
        for prefix, q in self.routes.items():
            if url.startswith(prefix):
                if not q:
                    raise AssertionError(f"no scripted response left for {url}")
                resp = q[0] if len(q) == 1 else q.popleft()
                return resp
        raise AssertionError(f"unexpected request to {url}")

    # ---- convenient scripted responses -------------------------------------------------
    @staticmethod
    def ok_json(name: str) -> Response:
        return 200, {"content-type": "application/json"}, fixture_bytes(name)

    @staticmethod
    def ok_json_obj(obj: object) -> Response:
        return 200, {"content-type": "application/json"}, json.dumps(obj).encode()

    @staticmethod
    def preview(seconds: float = 1.0, seed: int = 0) -> Response:
        return 200, {"content-type": "audio/wav"}, synth_wav(seconds, seed=seed)

    @staticmethod
    def status(code: int, retry_after: float | None = None) -> Response:
        hdrs: Headers = {}
        if retry_after is not None:
            hdrs["retry-after"] = str(retry_after)
        return code, hdrs, b'{"detail": "scripted"}'
