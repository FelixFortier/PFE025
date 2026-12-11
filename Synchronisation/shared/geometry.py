"""
geometry.py – pixel ↔ ray conversions shared by every block. Plain numpy functions.

Conventions (pipeline_plan.md section A):
  * pixel i spans [i, i+1], so its centre is at i + 0.5 (`PixelCentres`);
  * camera axes: x right, y down, z forward (OpenCV);
  * equirect: the centre column is +z, longitude grows to the right, the top row is up.

Phase 1 holds only what the preparer and the model adapters use. The alignment maths
(Umeyama, plane fit, tape scale, rotation fit) comes with phase 2, where it is used.
"""
from __future__ import annotations

import numpy as np

from shared.image_preparation import ImagePreparationRecord, PixelCentres


def unproject_erp(pixel_centres: PixelCentres, width: int, height: int,
                  lat_range_deg: tuple[float, float] = (90.0, -90.0)) -> np.ndarray:
    """Equirect pixel centres (u, v) → (N, 3) unit rays.

    lat_range_deg = (latitude of the top edge, latitude of the bottom edge); a full
    sphere is (+90, −90). Replaces views.erp_pixels_to_rays, which only does ±90°.
    """
    uv = np.asarray(pixel_centres, np.float64).reshape(-1, 2)
    lat_top, lat_bottom = np.radians(lat_range_deg[0]), np.radians(lat_range_deg[1])
    longitude = (uv[:, 0] / width - 0.5) * 2.0 * np.pi
    latitude = lat_top - uv[:, 1] / height * (lat_top - lat_bottom)
    return np.stack([np.cos(latitude) * np.sin(longitude),
                     -np.sin(latitude),
                     np.cos(latitude) * np.cos(longitude)], axis=1)


def unproject_perspective(pixel_centres: PixelCentres, intrinsics: dict) -> np.ndarray:
    """Perspective pixel centres (u, v) → (N, 3) rays with z = 1 (no distortion).

    intrinsics: fx, fy, cx, cy in the pixel-centre convention (cx = W/2 for a centred
    principal point).
    """
    uv = np.asarray(pixel_centres, np.float64).reshape(-1, 2)
    x = (uv[:, 0] - intrinsics["cx"]) / intrinsics["fx"]
    y = (uv[:, 1] - intrinsics["cy"]) / intrinsics["fy"]
    return np.stack([x, y, np.ones_like(x)], axis=1)


def opencv_camera_matrix_to_pixel_centre(K: np.ndarray) -> np.ndarray:
    """OpenCV / VGGT camera matrix (integer pixel centres) → the i+0.5 convention (cx, cy + 0.5)."""
    converted = np.array(K, np.float64, copy=True)
    converted[0, 2] += 0.5
    converted[1, 2] += 0.5
    return converted


def model_intrinsics_to_full_resolution(intrinsics_model: np.ndarray, record: ImagePreparationRecord,
                                        source: str = "model") -> dict:
    """Camera matrix of the model input (3×3, i+0.5 convention) → fx, fy, cx, cy of the
    source frame, undoing the preparer's crop and resize (block 2 step 5).

    Example: VGGT on an Ottica, 1280×720 cropped to 1268×720 and resized to 518×294:
    fx = fx_model·1268/518, and a centred model principal point lands on (640, 360).
    """
    K = np.asarray(intrinsics_model, np.float64)
    crop_x0, crop_y0 = record.crop_box[0], record.crop_box[1]
    return {
        "fx": float(K[0, 0] * record.scale_x),
        "fy": float(K[1, 1] * record.scale_y),
        "cx": float(crop_x0 + K[0, 2] * record.scale_x),
        "cy": float(crop_y0 + K[1, 2] * record.scale_y),
        "source": source,
    }


def depth_to_camera_points(depth: np.ndarray, projection: str, intrinsics: dict | None = None,
                           lat_range_deg: tuple[float, float] = (90.0, -90.0)) -> np.ndarray:
    """(H, W) depth on its own pixel grid → (H, W, 3) points in camera axes (OpenCV).

    equirect: depth is RADIAL (distance along the unit ray); perspective: PLANAR (z), with
    `intrinsics` fx, fy, cx, cy of that same grid in the pixel-centre convention.
    """
    height, width = depth.shape
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    pixels = np.stack([u.ravel(), v.ravel()], axis=1)
    if projection == "perspective":
        if intrinsics is None:
            raise ValueError("perspective depth needs intrinsics")
        rays = unproject_perspective(pixels, intrinsics)
    else:
        rays = unproject_erp(pixels, width, height, lat_range_deg)
    return (rays * depth.reshape(-1, 1)).reshape(height, width, 3)


def transform_points(points: np.ndarray, camera_to_world: np.ndarray) -> np.ndarray:
    """(..., 3) camera-axes points → the same shape in world (group) coordinates."""
    rotation, translation = np.asarray(camera_to_world)[:3, :3], np.asarray(camera_to_world)[:3, 3]
    return points @ rotation.T + translation


def is_rotation_matrix(rotation: np.ndarray, tolerance: float = 1e-3) -> bool:
    rotation = np.asarray(rotation, np.float64)
    return bool(np.allclose(rotation.T @ rotation, np.eye(3), atol=tolerance)
                and abs(np.linalg.det(rotation) - 1.0) < tolerance)
