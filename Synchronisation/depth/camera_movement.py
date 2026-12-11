"""camera_movement.py – 4.3: did a camera move between the calibration and the recording?

Compares the prepared calibration still with the prepared first frame of the clip (same
preparation, masks applied), from matched ORB features:
- panorama: matched pixels → unit rays → the rotation that best maps one set onto the other;
- perspective: RANSAC homography, then the median shift of its inlier matches.
Warning only (moved = above 0.3° / 2 px). It is the only check that names WHICH camera moved.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from shared.geometry import unproject_erp
from shared.image_preparation import PreparedImage

MOVED_ROTATION_DEG = 0.3
MOVED_SHIFT_PX = 2.0
MIN_MATCHES = 20
RATIO_TEST = 0.75


@dataclass
class CameraMovement:
    camera_id: str
    projection: str
    rotation_deg: float | None          # panorama
    shift_px: float | None              # perspective, at the prepared image's resolution
    match_count: int
    moved: bool
    message: str


def matched_pixels(still: PreparedImage, frame: PreparedImage) -> tuple[np.ndarray, np.ndarray]:
    """(N, 2) pixel centres (i + 0.5) in the still and the frame, after Lowe's ratio test."""
    orb = cv2.ORB_create(nfeatures=4000)
    found = []
    for image in (still, frame):
        grey = cv2.cvtColor(image.image_bgr, cv2.COLOR_BGR2GRAY)
        found.append(orb.detectAndCompute(grey, image.valid_mask.astype(np.uint8) * 255))
    (points_a, descriptors_a), (points_b, descriptors_b) = found
    if descriptors_a is None or descriptors_b is None or len(points_a) < 2 or len(points_b) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2))
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(descriptors_a, descriptors_b, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO_TEST * p[1].distance]
    a = np.array([points_a[m.queryIdx].pt for m in good], np.float64).reshape(-1, 2) + 0.5   # OpenCV: centre at i
    b = np.array([points_b[m.trainIdx].pt for m in good], np.float64).reshape(-1, 2) + 0.5
    return a, b


def rotation_between_rays(a: np.ndarray, b: np.ndarray, rounds: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """R with b ≈ R a (unit rays, Kabsch), refitted on the rays within max(0.5°, 3 × median) of it."""
    keep = np.ones(len(a), bool)
    for _ in range(rounds):
        u, _, vt = np.linalg.svd(a[keep].T @ b[keep])
        d = np.sign(np.linalg.det(vt.T @ u.T))
        rotation = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
        error = np.degrees(np.arccos(np.clip(np.sum((a @ rotation.T) * b, axis=1), -1, 1)))
        keep = error <= max(0.5, 3 * float(np.median(error)))
    return rotation, keep


def measure_camera_movement(camera_id: str, still: PreparedImage, frame: PreparedImage, projection: str,
                            lat_range_deg: tuple[float, float] | None = None) -> CameraMovement:
    a, b = matched_pixels(still, frame)
    if len(a) < MIN_MATCHES:
        return CameraMovement(camera_id, projection, None, None, len(a), False,
                              f"can't tell: only {len(a)} matched features (dark, blurred or very different scene?)")
    if projection.startswith("equirect"):
        height, width = still.image_bgr.shape[:2]
        rays_a = unproject_erp(a, width, height, lat_range_deg or (90.0, -90.0))
        rays_b = unproject_erp(b, width, height, lat_range_deg or (90.0, -90.0))
        rotation, keep = rotation_between_rays(rays_a, rays_b)
        angle = float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))
        moved = angle > MOVED_ROTATION_DEG
        return CameraMovement(camera_id, projection, angle, None, int(keep.sum()), moved,
                              f"{'MOVED' if moved else 'not moved'}: rotated {angle:.2f}° since the calibration "
                              f"({int(keep.sum())} matches)")
    _, inliers = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    inliers = inliers.ravel().astype(bool) if inliers is not None else np.ones(len(a), bool)
    shift = float(np.median(np.linalg.norm(b[inliers] - a[inliers], axis=1)))
    moved = shift > MOVED_SHIFT_PX
    return CameraMovement(camera_id, projection, None, shift, int(inliers.sum()), moved,
                          f"{'MOVED' if moved else 'not moved'}: image shifted {shift:.1f} px since the calibration "
                          f"({int(inliers.sum())} matches)")
