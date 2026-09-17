"""Golden scene — orbital observatory night shift (SCENE_AUTHORING §14).

Reference implementation used by scene authors, the golden-image test and V8/V12 calibration.
"""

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
