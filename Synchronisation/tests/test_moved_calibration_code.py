"""The code moved out of the old calibration/ package (2026-12-10) still works."""
import cv2
import numpy as np

from intrinsics.checkerboard_detection import (MIN_INTRINSIC_PICTURES, calibrate_perspective_intrinsics,
                                               detect_checkerboard_in_frame, intrinsics_for_image_size)
from intrinsics.checkerboard_pattern import PatternSpec
from shared.views import erp_pixels_to_rays, rays_to_erp_pixels


def _synthetic_corner_sets(pattern, K, count):
    """Corner pixels of the board seen by a camera with a known K, at several tilts."""
    corner_sets = []
    for i in range(count):
        rvec = np.array([0.25 * np.sin(i), 0.3 * np.cos(i * 1.3), 0.1 * i / count])
        tvec = np.array([-0.7, -0.45, 2.6 + 0.1 * i])
        pixels, _ = cv2.projectPoints(pattern.object_points(), rvec, tvec, K, np.zeros(5))
        corner_sets.append(pixels.reshape(-1, 2))
    return corner_sets


def test_intrinsics_recovered_from_synthetic_corners():
    pattern = PatternSpec()
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    corner_sets = _synthetic_corner_sets(pattern, K, MIN_INTRINSIC_PICTURES)
    result = calibrate_perspective_intrinsics(corner_sets, (1280, 720), pattern)
    assert abs(result["focal_px"][0] - 900) < 1 and abs(result["principal_point_px"][1] - 360) < 1
    assert result["rms_px"] < 0.01 and result["n_pictures"] == MIN_INTRINSIC_PICTURES
    K_half, _ = intrinsics_for_image_size(result, (640, 360))
    assert abs(K_half[0, 0] - 450) < 1
    assert intrinsics_for_image_size(result, (640, 640)) is None


def test_detects_a_drawn_checkerboard_in_a_perspective_frame():
    pattern = PatternSpec(cols=7, rows=5, square_mm=40)
    square_px = 60
    board = np.full(((pattern.rows + 1) * square_px, (pattern.cols + 1) * square_px), 255, np.uint8)
    for r in range(pattern.rows + 1):
        for c in range(pattern.cols + 1):
            if (r + c) % 2 == 0:
                board[r * square_px:(r + 1) * square_px, c * square_px:(c + 1) * square_px] = 0
    frame = np.full((720, 1280), 255, np.uint8)
    frame[100:100 + board.shape[0], 200:200 + board.shape[1]] = board
    detections = detect_checkerboard_in_frame(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), "perspective", pattern)
    assert len(detections) == 1 and detections[0].points.shape == (pattern.n_corners, 2)


def test_views_erp_round_trip():
    pixels = np.array([[100.5, 200.5], [1919.5, 959.5], [3000.0, 1500.0]])
    back = rays_to_erp_pixels(erp_pixels_to_rays(pixels, 3840, 1920), 3840, 1920)
    assert np.allclose(back, pixels, atol=1e-6)
