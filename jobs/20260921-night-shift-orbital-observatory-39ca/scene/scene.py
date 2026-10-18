"""Night shift in a ring-plane observatory: the ringed giant turns beyond the instrument bay
porthole while ice grains drift past the glass and the antenna truss glows below."""

from loopwright.effects import get_effect as E
from loopwright.engine import SceneCtx, Stack

APERTURE = (104, 12, 424, 244)
TRUSS_REGION = (104, 198, 424, 244)
# Near-glass debris sits in the lower two thirds of the opening (C1-5).
ICE_REGION = (104, 89, 424, 244)


def build(spec, sc: SceneCtx):
    return [
        # --- EXTERIOR_FAR: deep ring-plane space -------------------------------------------
        E("sky_gradient")(
            name="deep_space",
            stack=Stack.EXTERIOR_FAR,
            ramp="sky",
            stops=[0.0, 1.0],
            dither=True,
        ),
        E("starfield")(
            name="stars",
            stack=Stack.EXTERIOR_FAR,
            ramp="star",
            density=0.0022,
            twinkle_cycles=4,
            twinkle_depth=0.3,
            bright_fraction=0.06,
        ),
        # --- EXTERIOR_MID: the focal planet, the probe pass, the antenna truss --------------
        E("celestial_body")(
            name="ringed_giant",
            stack=Stack.EXTERIOR_MID,
            center=(214, 108),
            radius=56,
            rotation_cycles=1,
            terminator_angle_deg=145.0,
            illumination=0.5,
            bands=7,
            texture_scale=1.4,
            rings=True,
            ring_ramp="planet_night",
            ramp_day="planet_day",
            ramp_night="planet_night",
            atmosphere_rim=True,
            city_lights=False,
            city_ramp="city",
        ),
        E("moving_silhouette")(
            name="relay_probe",
            stack=Stack.EXTERIOR_MID,
            sprite="satellite_small",
            path="line",
            start=(444, 28),
            end=(92, 46),
            schedule_count=1,
            duration_frames=660,
            min_gap_frames=720,
            ramp="hull",
            color_index=3,
        ),
        E("silhouette_band")(
            name="truss",
            stack=Stack.EXTERIOR_MID,
            profile="hills",
            ramp="hull",
            color_index=0,
            edge_index=3,
            y_base=218,
            y_bottom=244,
            height=9,
            detail=0.2,
            tile_w=640,
            cycles=0,
            region=TRUSS_REGION,
        ),
        E("point_lights")(
            name="truss_lights",
            stack=Stack.EXTERIOR_MID,
            ramp="city",
            count=18,
            size=2,
            glow_rings=1,
            flicker_cycles=3,
            blink_fraction=0.05,
            attach_to="truss",
            depth_px=4,
            region=TRUSS_REGION,
        ),
        # --- EXTERIOR_NEAR: the primary motion ----------------------------------------------
        E("particles")(
            name="ice_drift",
            stack=Stack.EXTERIOR_NEAR,
            kind="drift",
            ramp="star",
            count=16,
            speed_cycles=1,
            speed_spread=3,
            size=1,
            glow_rings=1,
            wobble_px=2,
            wobble_cycles=3,
            region=ICE_REGION,
        ),
        # --- INTERIOR: frame, spill, then the props that occlude it --------------------------
        E("aperture_frame")(
            name="porthole",
            stack=Stack.INTERIOR,
            ramp="hull",
            thickness=12,
            bevel_steps=3,
            rivets=True,
            rivet_spacing=28,
            rivet_size=2,
        ),
        E("light_spill")(
            name="hull_glow",
            stack=Stack.INTERIOR,
            source_layer="ringed_giant",
            hull_ramp="hull",
            strength=0.5,
            falloff_px=40,
            steps=5,
            inner_px=12,
            sectors=48,
            pulse_cycles=0,
        ),
        E("interior_silhouettes")(
            name="scope_yoke",
            stack=Stack.INTERIOR,
            preset="seat_back",
            region=(0, 148, 136, 270),
            ramp="hull",
            color_index=2,
            rim_ramp="planet_day",
            rim_index=2,
            rim_px=1,
            detail=0.4,
        ),
        E("interior_silhouettes")(
            name="instrument_rack",
            stack=Stack.INTERIOR,
            preset="console_edge",
            region=(432, 120, 480, 270),
            ramp="hull",
            color_index=2,
            detail=0.3,
        ),
        E("indicator_leds")(
            name="status_leds",
            stack=Stack.INTERIOR,
            ramp="led",
            count=5,
            size=2,
            mode="breathe",
            blink_cycles=[2, 3, 4],
            region=(438, 196, 474, 210),
        ),
        # --- POST -----------------------------------------------------------------------------
        E("vignette")(name="vignette", strength=0.3, shape="ellipse"),
    ]
