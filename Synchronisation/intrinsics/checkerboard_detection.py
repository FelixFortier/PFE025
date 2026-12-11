"""
checkerboard_detection.py – Finding a checkerboard in a camera frame, and lens
calibration (intrinsics) of a perspective camera from several pictures of it.

Extracted 2026-12-10 from the old calibration/parameter_engine.py
(ParameterFindingEngine._detect_full, _calibrate_one_intrinsic, _intrinsics_for),
as plain functions without the engine's threads, files or UI state. Kept for the
future block 0 intrinsics tool (pipeline_plan.md, "Later"); nothing calls them yet.

Board frame: origin = first inner corner, X along a row of `cols` corners,
Y along a column, Z into the board, metres (see checkerboard_pattern.py).
Odd x odd boards (11 x 7) are symmetric: the corner order is chosen so the
origin is the corner that appears *higher* in the image, which assumes
roughly upright cameras and a board on a wall.

Lens model: cv2.calibrateCamera with 3 radial coefficients and no tangential
distortion (same model as the old MATLAB code).
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass

import cv2
import numpy as np

from intrinsics.checkerboard_pattern import PatternSpec, detect_precise
from shared.views import (ViewRenderer, eyes_for, is_panorama, view_by_name,
                          views_for)

MIN_INTRINSIC_PICTURES = 10


@dataclass
class CheckerboardDetection:
    eye: str               # "mono" | "left" | "right"
    view: str              # virtual view in which it was found ("main" for a perspective camera)
    points: np.ndarray     # (N, 2) corner pixels in the full camera frame

    def to_dict(self) -> dict:
        return {"eye": self.eye, "view": self.view,
                "points": np.round(self.points, 3).tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "CheckerboardDetection":
        return cls(d["eye"], d["view"], np.asarray(d["points"], np.float64))


def detect_checkerboard_in_frame(frame: np.ndarray, projection: str,
                                 pattern: PatternSpec,
                                 renderer: ViewRenderer | None = None,
                                 view_names: list[str] | None = None
                                 ) -> list[CheckerboardDetection]:
    """Accurate detection of the board in one full frame.

    Perspective camera: searched directly, at most one detection.
    Panorama: searched in virtual pinhole views (all of them, or only
    `view_names`), per eye; for each eye the view where the board is the most
    central is kept, and its corners are mapped back to panorama pixels.
    """
    if not is_panorama(projection):
        corners = detect_precise(frame, pattern)
        return [] if corners is None else [
            CheckerboardDetection("mono", "main", corners.reshape(-1, 2))]
    renderer = renderer or ViewRenderer()
    names = view_names or [v.name for v in views_for(projection)]
    detections = []
    for eye in eyes_for(projection):
        best = None
        for name in names:
            view = view_by_name(projection, name)
            image, geometry = renderer.render(frame, projection, view, eye, None)
            corners = detect_precise(image, pattern)
            if corners is None:
                continue
            corner_pixels = corners.reshape(-1, 2)
            distance_from_centre = np.linalg.norm(corner_pixels.mean(axis=0) - geometry.c)
            if best is None or distance_from_centre < best[0]:
                best = (distance_from_centre,
                        CheckerboardDetection(eye, name, geometry.to_source(corner_pixels)))
        if best:
            detections.append(best[1])
    return detections


def calibrate_perspective_intrinsics(corner_points_per_picture: list[np.ndarray],
                                     image_size: tuple[int, int],
                                     pattern: PatternSpec,
                                     picture_ids: list[str] | None = None) -> dict:
    """Lens calibration from >= MIN_INTRINSIC_PICTURES pictures of the board,
    all at the same `image_size` (width, height), board tilted differently in each.

    corner_points_per_picture: one (N, 2) array of corner pixels per picture.
    Returns K, distortion (k1 k2 p1 p2 k3), the undistorted K, the overall and
    per-picture reprojection error. Raises cv2.error if OpenCV cannot solve it.
    """
    object_points = [pattern.object_points()] * len(corner_points_per_picture)
    image_points = [np.asarray(p, np.float32).reshape(-1, 1, 2)
                    for p in corner_points_per_picture]
    size = tuple(int(v) for v in image_size)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, size, None, None,
        flags=cv2.CALIB_ZERO_TANGENT_DIST)
    per_picture_rms = []
    for obj, img, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        per_picture_rms.append(float(np.sqrt(np.mean(np.sum((projected - img) ** 2, axis=2)))))
    K_undistorted, _ = cv2.getOptimalNewCameraMatrix(K, dist, size, 0, size)
    ids = picture_ids or [str(i) for i in range(len(per_picture_rms))]
    return {
        "image_size": list(size),
        "K": K.tolist(),
        "dist": dist.ravel().tolist(),          # k1 k2 p1 p2 k3
        "K_undistorted": K_undistorted.tolist(),
        "focal_px": [float(K[0, 0]), float(K[1, 1])],
        "principal_point_px": [float(K[0, 2]), float(K[1, 2])],
        "rms_px": float(rms),
        "per_picture_rms_px": dict(zip(ids, per_picture_rms)),
        "n_pictures": len(per_picture_rms),
        "calibrated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }


def intrinsics_for_image_size(intrinsics: dict, image_size: tuple[int, int]
                              ) -> tuple[np.ndarray, np.ndarray] | None:
    """K and distortion from `calibrate_perspective_intrinsics`'s result, scaled to
    another resolution of the same aspect ratio. None if the aspect ratio differs
    or the result has no K."""
    if not intrinsics or "K" not in intrinsics:
        return None
    K = np.array(intrinsics["K"], np.float64)
    dist = np.array(intrinsics["dist"], np.float64)
    calibrated_width, calibrated_height = intrinsics["image_size"]
    width, height = image_size
    if (width, height) != (calibrated_width, calibrated_height):
        if abs(width / height - calibrated_width / calibrated_height) > 1e-3:
            return None
        K = K.copy()
        K[:2] *= width / calibrated_width
    return K, dist
