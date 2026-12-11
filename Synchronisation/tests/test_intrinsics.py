"""Block 0 lens calibration: profile, field of view, checkerboard calibrator, undistortion (2026-12-10)."""
import math
from pathlib import Path

import cv2
import numpy as np

from intrinsics.checkerboard_calibrator import CheckerboardIntrinsicsCalibrator
from intrinsics.checkerboard_pattern import PatternSpec
from intrinsics.intrinsics_profile import (CameraIntrinsicsProfile, check_intrinsics_profile,
                                           profile_from_field_of_view)
from shared.camera_settings import CameraSettings
from shared.image_preparation import FULL_RESOLUTION, CameraImagePreparer

TRUE_K = np.array([[1000.0, 0, 652.0], [0, 1000.0, 355.0], [0, 0, 1]])     # OpenCV convention
TRUE_DIST = np.array([-0.28, 0.11, 0.0, 0.0, 0.0])


def _ottica():
    return CameraSettings("ottica_4k_1", "Ottica 1", "Ottica 4K", "ndi", "perspective", (1280, 720), False, None,
                          None, None, "highest", None, None)


def _board_views(pattern, count=15):
    """Corner pixels of the board seen at varied tilts/positions by the true lens (with distortion)."""
    rng = np.random.default_rng(1)
    views = []
    while len(views) < count:
        rvec = rng.uniform([-0.6, -0.6, -0.3], [0.6, 0.6, 0.3])
        tvec = np.array([rng.uniform(-1.2, 0.2), rng.uniform(-0.7, 0.0), rng.uniform(2.2, 4.0)])
        pixels, _ = cv2.projectPoints(pattern.object_points(), rvec, tvec, TRUE_K, TRUE_DIST)
        pixels = pixels.reshape(-1, 2)
        if (pixels.min(0) > 5).all() and pixels[:, 0].max() < 1275 and pixels[:, 1].max() < 715:
            views.append(pixels + rng.normal(0, 0.1, pixels.shape))
    return views


def test_checkerboard_calibrator_recovers_the_lens():
    pattern = PatternSpec()
    calibrator = CheckerboardIntrinsicsCalibrator(_ottica(), pattern)
    for i, corners in enumerate(_board_views(pattern)):
        calibrator.add_detected_corners(corners, (1280, 720), f"p{i}")
    profile, rms = calibrator.solve(note="zoom 1x")
    assert rms < 0.3 and profile.source == "checkerboard" and profile.n_pictures == 15
    assert abs(profile.fx - 1000) < 5 and abs(profile.cx - 652.5) < 3 and abs(profile.cy - 355.5) < 3
    assert abs(profile.distortion[0] - TRUE_DIST[0]) < 0.03
    assert calibrator.coverage_map().sum() > 0 and profile.note == "zoom 1x"
    warnings = check_intrinsics_profile(profile, (1280, 720))
    assert not any("reprojection" in w or "pictures" in w for w in warnings), warnings
    assert calibrator.remove_view("p0") is not None and len(calibrator.views) == 14


def test_field_of_view_maths_and_warnings():
    horizontal = profile_from_field_of_view("o", (1280, 720), 90.0)
    assert math.isclose(horizontal.fx, 640.0) and horizontal.cx == 640 and horizontal.cy == 360
    diagonal = profile_from_field_of_view("o", (1280, 720), horizontal.field_of_view_deg()["diagonal"], "diagonal")
    assert math.isclose(diagonal.fx, 640.0)
    assert any("approximate" in w for w in check_intrinsics_profile(horizontal))
    bad = CameraIntrinsicsProfile("o", (1280, 720), 900, 1000, 800, 360, [0] * 5, "manual")
    warnings = check_intrinsics_profile(bad, (1920, 1080))
    assert any("fx and fy" in w for w in warnings) and any("principal point" in w for w in warnings)
    assert any("rescaled" in w for w in warnings)


def test_profile_save_load_and_rescale(tmp_path):
    profile = CameraIntrinsicsProfile("o", (1280, 720), 1000.0, 1001.0, 640.5, 360.5, [-0.2, 0.1, 0, 0, 0],
                                      "manual", note="zoom wide")
    path = tmp_path / "lens_profiles" / "o.json"
    profile.save(path)
    assert CameraIntrinsicsProfile.load(path) == profile
    half = profile.scaled_to((640, 360))
    assert math.isclose(half.fx, 500.0) and math.isclose(half.cx, 320.25)
    assert profile.scaled_to((1000, 1000)) is None
    assert np.allclose(profile.camera_matrix_opencv()[:2, 2], [640.0, 360.0])


def test_preparer_undistorts_with_the_profile():
    profile = CameraIntrinsicsProfile("ottica_4k_1", (1280, 720), TRUE_K[0, 0], TRUE_K[1, 1], TRUE_K[0, 2] + 0.5,
                                      TRUE_K[1, 2] + 0.5, list(TRUE_DIST), "manual")
    ideal = np.array([[1150.0, 620.0]])                       # where a straight lens would see the point (OpenCV px)
    ray = np.array([[(ideal[0, 0] - TRUE_K[0, 2]) / TRUE_K[0, 0], (ideal[0, 1] - TRUE_K[1, 2]) / TRUE_K[1, 1], 1.0]])
    distorted, _ = cv2.projectPoints(ray, np.zeros(3), np.zeros(3), TRUE_K, TRUE_DIST)
    frame = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(frame, tuple(int(round(v)) for v in distorted.ravel()), 4, (255, 255, 255), -1)
    prepared = CameraImagePreparer(_ottica(), lens_profile=profile).prepare(frame, FULL_RESOLUTION)
    ys, xs = np.nonzero(prepared.image_bgr[:, :, 0] > 128)
    assert prepared.record.undistorted
    assert abs(xs.mean() - ideal[0, 0]) < 1.5 and abs(ys.mean() - ideal[0, 1]) < 1.5
    assert prepared.valid_mask.all()          # barrel: every output pixel has a source (the outer content is cropped)
    pincushion = CameraIntrinsicsProfile("ottica_4k_1", (1280, 720), 1000.0, 1000.0, 640.0, 360.0, [0.3, 0, 0, 0, 0], "manual")
    prepared = CameraImagePreparer(_ottica(), lens_profile=pincushion).prepare(frame, FULL_RESOLUTION)
    assert not prepared.valid_mask[0, 0] and prepared.valid_mask[360, 640]   # pincushion: empty corners are invalid


def test_main_app_reads_the_profile_the_tool_saves():
    """The tool saves lens_profiles/<id>.json next to config.json and writes that relative path in the
    config; the main app's settings must resolve it to the same file, whatever the working folder."""
    import inspect
    import config
    from intrinsics.intrinsics_profile import PROFILE_FOLDER_NAME, profile_path_for
    from intrinsics.intrinsics_tool_window import IntrinsicsToolWindow
    from shared.camera_settings import APP_FOLDER, load_camera_settings
    configs = {"models": [{"name": "Ottica 4K", "projection": "perspective"}],
               "cameras": [{"id": "ottica_4k_1", "model": "Ottica 4K", "lens_profile": f"{PROFILE_FOLDER_NAME}/ottica_4k_1.json"}]}
    resolved = load_camera_settings(configs)["ottica_4k_1"].lens_profile_path
    assert resolved == profile_path_for("ottica_4k_1")
    assert inspect.signature(IntrinsicsToolWindow.__init__).parameters["app_folder"].default == APP_FOLDER
    assert Path(config._CONFIG_PATH).parent == APP_FOLDER
