"""depth_report.py – 4.9 report helpers (plain numpy / OpenCV).

- cross_reproject: camera A's depth → world points (rig poses) → seen from camera B: B's depth
  there divided by the distance expected from A. ≈ 1 when both cameras' metres and poses agree.
  Occlusions (B sees something else in front / behind) are left out: only ratios within ±30 %
  count, and the share within ±5 % is reported.
- depth_precision_table: the depth step of TMIV's 10-bit atlas at a few distances. Depth is
  stored as disparity (65535·near/d, 16 bit, then 10 bit in the atlas): 1023 levels over
  [0, 1/near], so the step at distance d is d² / (near · 1023).
- depth_preview: a colour image of one tick's depth (near = red, far = blue, invalid = black).
"""
from __future__ import annotations

import cv2
import numpy as np

from shared.camera_rig import CameraRigEntry
from shared.geometry import unproject_erp, unproject_perspective
from shared.image_preparation import ImagePreparationRecord

AGREEMENT_BAND = 0.30
AGREEMENT_GOOD = 0.05
PRECISION_DISTANCES_M = (1.0, 3.0, 5.0, 10.0, 15.0)
ATLAS_LEVELS = 1023


def _erp_frame(entry: CameraRigEntry, record: ImagePreparationRecord) -> tuple[int, int, int]:
    """(width, height, first row) of the panorama the latitude range refers to (Suometry: one eye)."""
    width, height = record.source_size
    if record.eye_rows:
        return width, record.eye_rows[1] - record.eye_rows[0], record.eye_rows[0]
    return width, height, 0


def _perspective_intrinsics(entry: CameraRigEntry, record: ImagePreparationRecord) -> dict:
    """The rig's intrinsics (texture resolution) brought to the source frame of the record."""
    sx = record.source_size[0] / entry.texture_resolution[0]
    sy = record.source_size[1] / entry.texture_resolution[1]
    i = entry.intrinsics
    return {"fx": i["fx"] * sx, "fy": i["fy"] * sy, "cx": i["cx"] * sx, "cy": i["cy"] * sy}


def grid_points(entry: CameraRigEntry, record: ImagePreparationRecord, depth: np.ndarray, valid: np.ndarray,
                stride: int = 1) -> np.ndarray:
    """(N, 3) world points (metres) of the valid pixels of a depth map on the model grid."""
    rows, columns = np.nonzero(valid[::stride, ::stride])
    rows, columns = rows * stride, columns * stride
    source = record.output_to_source_pixel(np.stack([columns + 0.5, rows + 0.5], axis=1))
    values = depth[rows, columns].astype(np.float64)
    if entry.projection == "perspective":
        points = unproject_perspective(source, _perspective_intrinsics(entry, record)) * values[:, None]
    else:
        width, height, top = _erp_frame(entry, record)
        source[:, 1] -= top
        points = unproject_erp(source, width, height, entry.lat_range_deg or (90.0, -90.0)) * values[:, None]
    pose = np.asarray(entry.camera_to_world, np.float64)
    return points @ pose[:3, :3].T + pose[:3, 3]


def project_to_grid(entry: CameraRigEntry, record: ImagePreparationRecord, world: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray]:
    """World points → (N, 2) model-grid pixel coordinates and the depth this camera would measure
    (radial for panoramas, z for perspective); NaN where the camera can't see the point."""
    pose = np.asarray(entry.camera_to_world, np.float64)
    local = (world - pose[:3, 3]) @ pose[:3, :3]
    if entry.projection == "perspective":
        intrinsics = _perspective_intrinsics(entry, record)
        z = local[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            source = np.stack([intrinsics["fx"] * local[:, 0] / z + intrinsics["cx"],
                               intrinsics["fy"] * local[:, 1] / z + intrinsics["cy"]], axis=1)
        expected = np.where(z > 0, z, np.nan)
    else:
        width, height, top_row = _erp_frame(entry, record)
        top, bottom = entry.lat_range_deg or (90.0, -90.0)
        radius = np.linalg.norm(local, axis=1)
        longitude = np.arctan2(local[:, 0], local[:, 2])
        latitude = np.degrees(np.arcsin(np.clip(-local[:, 1] / np.maximum(radius, 1e-12), -1, 1)))
        source = np.stack([(longitude / (2 * np.pi) + 0.5) * width,
                           (top - latitude) / (top - bottom) * height + top_row], axis=1)
        expected = radius
    return record.source_to_output_pixel(source), expected


def cross_reproject(entry_a: CameraRigEntry, record_a: ImagePreparationRecord, depth_a: np.ndarray,
                    valid_a: np.ndarray, entry_b: CameraRigEntry, record_b: ImagePreparationRecord,
                    depth_b: np.ndarray, valid_b: np.ndarray, stride: int = 4) -> dict | None:
    """A's depth seen from B. None when fewer than 500 points land on B's valid pixels."""
    world = grid_points(entry_a, record_a, depth_a, valid_a, stride)
    grid, expected = project_to_grid(entry_b, record_b, world)
    measured = sample_bilinear(depth_b, valid_b, grid)
    ratio = measured / expected
    ratio = ratio[np.isfinite(ratio)]
    kept = ratio[np.abs(ratio - 1) < AGREEMENT_BAND]
    if len(kept) < 500:
        return None
    return {"ratio": float(np.median(kept)), "median_error": float(np.median(np.abs(kept - 1))),
            "within_5_pct": float(np.mean(np.abs(kept - 1) < AGREEMENT_GOOD)),
            "points": int(len(kept)), "overlap": float(len(kept) / max(1, len(world)))}


def sample_bilinear(depth: np.ndarray, valid: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Depth at continuous grid coordinates (pixel centres at i + 0.5), interpolated in 1/depth
    between the 4 nearest pixels; NaN outside or when one of the 4 is invalid (an edge)."""
    x, y = grid[:, 0] - 0.5, grid[:, 1] - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    height, width = depth.shape
    inside = np.isfinite(x0) & np.isfinite(y0) & (x0 >= 0) & (y0 >= 0) & (x0 < width - 1) & (y0 < height - 1)
    out = np.full(len(grid), np.nan)
    i, j = x0[inside].astype(int), y0[inside].astype(int)
    fx, fy = x[inside] - i, y[inside] - j
    corners = [(j, i, (1 - fx) * (1 - fy)), (j, i + 1, fx * (1 - fy)), (j + 1, i, (1 - fx) * fy), (j + 1, i + 1, fx * fy)]
    ok = np.ones(len(i), bool)
    inverse = np.zeros(len(i))
    for row, column, weight in corners:
        ok &= valid[row, column]
        with np.errstate(divide="ignore"):
            inverse += weight / depth[row, column].astype(np.float64)
    out[np.nonzero(inside)[0][ok]] = 1 / inverse[ok]
    return out


def depth_precision_table(near_m: float) -> dict[str, float]:
    """10-bit atlas depth step (millimetres) at PRECISION_DISTANCES_M for this near."""
    return {f"{d:g} m": round(1000 * d * d / (near_m * ATLAS_LEVELS), 1) for d in PRECISION_DISTANCES_M}


def report_near(depth: np.ndarray, valid: np.ndarray) -> float:
    """Near used for the precision table: 95 % of the 0.5th percentile of the valid depth (block 5
    chooses the TMIV near itself)."""
    values = depth[valid].astype(np.float32)
    return float(max(0.1, 0.95 * np.percentile(values, 0.5))) if values.size else float("nan")


def depth_preview(depth: np.ndarray, valid: np.ndarray, near_m: float, far_m: float) -> np.ndarray:
    """BGR image: near red → far blue (turbo on disparity), invalid black, range written on it."""
    with np.errstate(divide="ignore", invalid="ignore"):
        level = (1 / depth.astype(np.float32) - 1 / far_m) / (1 / near_m - 1 / far_m)
    level = np.clip(np.nan_to_num(level), 0, 1)
    image = cv2.applyColorMap((level * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    image[~valid] = 0
    cv2.putText(image, f"{near_m:.1f}-{far_m:.1f} m", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return image
