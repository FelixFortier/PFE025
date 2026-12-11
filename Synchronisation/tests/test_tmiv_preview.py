import numpy as np

from tmiv.tmiv_preview import glide_trace, viewport_camera


def test_glide_starts_and_ends_on_the_cameras_and_turns_the_short_way():
    a = {"Position": [1, 2, 3], "Rotation": [170, 0, 0]}
    b = {"Position": [4, 2, 3], "Rotation": [-170, 10, 0]}
    rows = glide_trace(a, b, 11)
    assert np.allclose(rows[0], [0, 0, 0, 170, 0, 0]) and np.allclose(rows[-1], [3, 0, 0, 190, 10, 0])
    assert np.all(np.diff(rows[:, 3]) >= 0)                  # 170 → 190 (= -170), not back through 0


def test_viewport_keeps_the_lens_field_of_view():
    ottica = {"Name": "o", "Projection": "Perspective", "Resolution": [1280, 720], "Focal": [800, 800],
              "Principle_point": [640, 360], "Position": [0, 0, 0], "Rotation": [0, 0, 0]}
    assert viewport_camera(ottica, (960, 540))["Focal"] == [600, 600]
    insta = {"Name": "i", "Projection": "Equirectangular", "Resolution": [1920, 960], "Hor_range": [-180, 180]}
    assert viewport_camera(insta, (960, 540))["Focal"] == [480, 480] and "Hor_range" not in viewport_camera(insta)
