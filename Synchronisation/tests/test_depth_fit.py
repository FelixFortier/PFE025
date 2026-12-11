"""Block 4, 3.3: reference depth (4.6) and the scale fit (4.7) on a synthetic box room.
Test plan: docs/test_plan_phase3_4.md U10–U12."""
import numpy as np
import pytest

from depth.depth_fit import (build_reference_depth, fit_depth_scale, resample_to_grid, static_pixels,
                             tile_index)
from shared.geometry import unproject_erp
from shared.image_preparation import ImagePreparationRecord

ROOM = np.array([4.0, 6.0, 1.5])            # half sizes (m) of a box room around the camera


def record(source, output):
    sx, sy = source[0] / output[0], source[1] / output[1]
    return ImagePreparationRecord("cam", source, None, (0, 0, *source), output, sx, sy, False, [])


def erp_room(width, height):
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    rays = unproject_erp(np.stack([u.ravel(), v.ravel()], 1), width, height)
    return np.min(ROOM / np.maximum(np.abs(rays), 1e-9), axis=1).reshape(height, width)   # radial distance


def perspective_wall(width, height, f, z=5.0):
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    radial = z * np.sqrt(((u - width / 2) / f) ** 2 + ((v - height / 2) / f) ** 2 + 1)
    return np.full((height, width), z), radial                                         # planar, radial


def samples(reference, prediction, weight):
    use = weight > 0
    return reference[use], prediction[use], weight[use], tile_index(*reference.shape)[use]


def test_reference_is_moved_onto_the_model_grid_with_edges_and_poles_down_weighted():
    calibration = erp_room(128, 64)                      # calibration grid: half the model grid
    reference = build_reference_depth(calibration, np.ones_like(calibration, bool), record((256, 128), (128, 64)),
                                      2.0, "radial", record((256, 128), (256, 128)), "radial", (90.0, -90.0))
    assert reference.depth.shape == (128, 256)
    assert np.allclose(reference.depth[::2, ::2], 2 * calibration)          # nearest pixel, × to_metres
    assert reference.weight[64].max() > 0.99 and reference.weight[0].max() < 0.02   # equator vs pole
    assert (reference.weight[reference.depth > 0] == 0).mean() > 0.01        # box edges dropped
    with pytest.raises(ValueError, match="radial.*planar"):
        build_reference_depth(calibration, np.ones_like(calibration, bool), record((256, 128), (128, 64)), 1.0,
                              "radial", record((256, 128), (256, 128)), "planar")
    values, valid = resample_to_grid(np.ones((4, 4)), np.ones((4, 4), bool), record((8, 8), (4, 4)),
                                     record((16, 16), (16, 16)))             # other source size: scaled
    assert valid.all() and values.shape == (16, 16)


def test_fit_recovers_k_despite_noise_and_a_moving_person():
    rng = np.random.default_rng(0)
    truth = erp_room(256, 128)
    prediction = truth / 1.12 * rng.normal(1, 0.02, truth.shape)            # model reads 12 % short
    prediction[40:100, 100:140] = 1.0                                        # a person, not in the reference
    weight = np.cos(np.radians(90 - (np.arange(128) + 0.5) * 180 / 128))[:, None] * np.ones((1, 256))
    fit = fit_depth_scale("insta", *samples(truth, prediction, weight), static_fraction=0.9, frames_used=1)
    assert fit.k == pytest.approx(1.12, rel=0.005), fit
    assert fit.flatness < 0.03 and not fit.warnings, fit.warnings
    assert all(abs(k / 1.12 - 1) < 0.01 for k, _ in filter(None, fit.k_by_distance.values()))


def test_fit_warnings_radial_planar_mix_up_scale_range_and_few_static_pixels():
    planar, radial = perspective_wall(160, 90, f=80)
    mixed = fit_depth_scale("ottica", *samples(planar, radial, np.ones_like(planar)), 0.9, 1, perspective=True)
    assert mixed.flatness > 0.10 and any("radial/planar" in w for w in mixed.warnings), mixed.warnings
    tilted = planar * np.linspace(0.92, 1.08, 90)[:, None]                   # ceiling vs floor, not a mix-up
    tilt = fit_depth_scale("ottica", *samples(tilted, planar, np.ones_like(planar)), 0.9, 1, perspective=True)
    assert "upper half -" in tilt.warnings[0] and "radial/planar" not in tilt.warnings[0], tilt.warnings
    far = fit_depth_scale("ottica", *samples(planar, planar / 2, np.ones_like(planar)), 0.02, 1)
    assert far.k == pytest.approx(2.0) and len(far.warnings) == 2, far.warnings     # out of range + few static
    assert fit_depth_scale("ottica", *[a[:10] for a in samples(planar, planar, np.ones_like(planar))], 0.9, 1
                           ).warnings[0].startswith("only 10")


def test_static_pixels_textured_moved_and_plain_walls():
    rng = np.random.default_rng(1)
    still = rng.integers(0, 255, (60, 80)).astype(np.uint8)
    still[:, 60:] = 120                                                       # a plain wall on the right
    frame = still.copy()
    frame[10:30, 10:30] = rng.integers(0, 255, (20, 20))                     # something moved here
    frame[40:, 70:] = 200                                                     # the light changed on the wall
    static = static_pixels(frame, still, np.ones_like(still, bool))
    assert static[45, 30] and static[30, 65]                                  # same texture, same plain wall
    assert not static[20, 20] and not static[50, 75]
