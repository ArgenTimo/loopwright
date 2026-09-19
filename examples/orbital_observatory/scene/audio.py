"""Golden scene soundscape (SCENE_AUTHORING §7): life-support air bed, granular hull hum, rare relay
clicks. Procedural built-in assets only (no network)."""

from loopwright.audio import (
    Bed,
    EventTrack,
    GranularTexture,
    HighPass,
    LowPass,
    Mix,
    SlowLFO,
    SynthDrone,
    SynthNoise,
)


def build_audio(spec, ac):
    lib = ac.assets
    return Mix(
        target_lufs=spec.audio.target_lufs,
        tracks=[
            # bed: filtered brown noise "air", slowly breathing
            Bed(
                "air",
                SynthNoise("brown"),
                filters=[HighPass(30), LowPass(900)],
                gain_db=-6,
                lfo=SlowLFO(period_s=(40, 90), depth_db=1.5),
                width=0.8,
            ),
            # body: granular machine hum from the built-in texture, plus a quiet tonal drone
            GranularTexture(
                "hull_hum",
                lib.query(["hum", "machine", "low"], min_duration_s=8),
                grain_s=(4, 9),
                overlap=0.5,
                gain_db=-14,
                pitch_semitones=(-1, 0),
                width=0.7,
            ),
            Bed(
                "drone",
                SynthDrone(55.0, partials=[(1, 0), (2, -14), (3, -22)], detune_cents=4),
                filters=[LowPass(400)],
                gain_db=-24,
                width=0.6,
            ),
            # detail: rare soft relay clicks, panned, slightly varied, with a little room
            EventTrack(
                "relay_clicks",
                lib.query(["click", "relay", "mechanical"]),
                rate_per_min=0.6,
                min_gap_s=45,
                gain_db=(-30, -24),
                pan=(-0.5, 0.5),
                pitch_semitones=(-1, 1),
                reverb=0.35,
            ),
        ],
    )
