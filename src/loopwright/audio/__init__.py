"""Loopwright audio engine (ARCHITECTURE §8). Public names are the runtime contract used by
``jobs/<id>/scene/audio.py`` (SCENE_AUTHORING §7)."""

from typing import Any

from loopwright.audio.base import Filter, Mix, Modulator, Source, Track
from loopwright.audio.ctx import AudioCtx

__all__ = ["AudioCtx", "Filter", "Mix", "Modulator", "Source", "Track"]


def __getattr__(name: str) -> Any:
    # Lazy re-exports so importing the package never pulls scipy/soundfile until needed.
    lazy = {
        "SynthNoise": "loopwright.audio.sources",
        "SynthDrone": "loopwright.audio.sources",
        "SynthImpulses": "loopwright.audio.sources",
        "LowPass": "loopwright.audio.filters",
        "HighPass": "loopwright.audio.filters",
        "BandPass": "loopwright.audio.filters",
        "Shelf": "loopwright.audio.filters",
        "SlowLFO": "loopwright.audio.filters",
        "Reverb": "loopwright.audio.filters",
        "Bed": "loopwright.audio.tracks",
        "GranularTexture": "loopwright.audio.tracks",
        "EventTrack": "loopwright.audio.tracks",
        "RhythmTrack": "loopwright.audio.tracks",
        "AssetLibrary": "loopwright.audio.assets",
        "AssetPool": "loopwright.audio.assets",
        "AssetPoolEmpty": "loopwright.audio.assets",
    }
    if name in lazy:
        import importlib

        return getattr(importlib.import_module(lazy[name]), name)
    raise AttributeError(name)
