"""tmiv_conventions.py – block 5.1/5.2/5.5: our rig → TMIV camera parameters and sequence json.

Axes. Rig world = TMIV world (x forward, y left, z up, metres). Our camera axes are OpenCV
(x right, y down, z forward); TMIV camera axes are x forward, y left, z up. A TMIV camera-axis
vector v becomes M·v in OpenCV axes, so R_tmiv = R_cv · M (both camera → world).
Euler angles: R = Rz(yaw)·Ry(pitch)·Rx(roll), degrees (TMIV Common/Quaternion.h).
Projections (TMIV Renderer/Projector.h, checked 2026-12-11):
- ERP: phi = Hor max at u = 0, decreasing to the right; theta = Ver max at the top; radial depth.
  Our ERP (longitude grows to the right from +z) is the same picture with Hor [-180, 180].
- Perspective: depth = distance along the forward axis (planar, as ours); Principle_point is
  in the pixel-centre (i + 0.5) convention like the rig's cx, cy: copied as is.
"""
from __future__ import annotations

import numpy as np

from shared.camera_rig import CameraRigEntry

OPENCV_FROM_TMIV = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
NEAR_FACTOR = 0.9
NEAR_PERCENTILE = 0.5
NEAR_SAMPLE_TICKS = 50
MAX_DEPTH_M = 999.0                    # TMIV treats ≥ 999.999 m as invalid


def rotation_from_euler(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    return rz @ ry @ rx


def opencv_pose_to_tmiv(camera_to_world: np.ndarray) -> tuple[list[float], list[float], list[str]]:
    """→ (Position, [yaw, pitch, roll] in degrees, warnings)."""
    pose = np.asarray(camera_to_world, np.float64)
    r = pose[:3, :3] @ OPENCV_FROM_TMIV
    yaw = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
    pitch = np.degrees(np.arcsin(np.clip(-r[2, 0], -1, 1)))
    roll = np.degrees(np.arctan2(r[2, 1], r[2, 2]))
    warnings = []
    if abs(pitch) > 89:
        warnings.append(f"pitch {pitch:.1f}°: yaw and roll are ambiguous near ±90°")
    error = np.abs(rotation_from_euler(yaw, pitch, roll) - r).max()
    if error > 1e-4:                                   # float rounding of a saved rig is ~1e-6
        warnings.append(f"Euler round trip off by {error:.1e}")
    return [float(v) for v in pose[:3, 3]], [float(yaw), float(pitch), float(roll)], warnings


def choose_near(depth: np.ndarray, valid: np.ndarray) -> float:
    """near = 0.9 × the 0.5th percentile of the valid depth, over ≤ 50 ticks spread over the clip."""
    ticks = np.unique(np.linspace(0, len(depth) - 1, min(len(depth), NEAR_SAMPLE_TICKS)).round().astype(int))
    values = np.concatenate([np.asarray(depth[t], np.float32)[np.asarray(valid[t])] for t in ticks])
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        raise ValueError("no valid depth to choose near from")
    return float(NEAR_FACTOR * np.percentile(values, NEAR_PERCENTILE))


ALLOWED_SCALES = (1.0, 0.5, 0.25)          # full, half, quarter resolution


def scaled_size(size: tuple[int, int], scale: float) -> tuple[int, int]:
    if scale not in ALLOWED_SCALES:
        raise ValueError(f"resolution scale {scale} not in {ALLOWED_SCALES}")
    return int(round(size[0] * scale)), int(round(size[1] * scale))


def build_tmiv_camera(entry: CameraRigEntry, near_m: float, scale: float = 1.0) -> tuple[dict, list[str]]:
    """scale: the exported texture is the rig's texture resolution × scale (focal and principal
    point scale with it; principal point in the OpenCV convention, pixel i centred at i)."""
    position, rotation, warnings = opencv_pose_to_tmiv(entry.camera_to_world)
    width, height = scaled_size(entry.texture_resolution, scale)
    if width % 2 or height % 2:
        warnings.append(f"{entry.camera_id}: texture {width}x{height} is not even (TMIV needs even sizes)")
    camera = {"Name": entry.camera_id, "Position": position, "Rotation": rotation,
              "Resolution": [width, height], "BitDepthColor": 8, "BitDepthDepth": 16,
              "ColorSpace": "YUV420", "DepthColorSpace": "YUV420", "HasInvalidDepth": True,
              "Depth_range": [round(float(near_m), 6), "inf"], "Depthmap": 1, "Background": 1}
    if entry.projection == "perspective":
        i = entry.intrinsics
        camera.update(Projection="Perspective", Focal=[float(i["fx"]) * scale, float(i["fy"]) * scale],
                      Principle_point=[(float(i["cx"]) + 0.5) * scale - 0.5, (float(i["cy"]) + 0.5) * scale - 0.5])
    else:
        top, bottom = entry.lat_range_deg or (90.0, -90.0)
        camera.update(Projection="Equirectangular", Hor_range=[-180.0, 180.0], Ver_range=[float(bottom), float(top)])
    return camera, [f"{entry.camera_id}: {w}" if not w.startswith(entry.camera_id) else w for w in warnings]


def build_sequence_config(cameras: list[dict], fps: int, frame_count: int, content_name: str) -> dict:
    if fps != int(fps) or fps <= 0:
        raise ValueError(f"TMIV needs a whole, positive frame rate (got {fps})")
    centre = np.mean([c["Position"] for c in cameras], axis=0)
    return {"Version": "4.0", "Content_name": content_name, "Fps": int(fps), "Frames_number": int(frame_count),
            "BoundingBox_center": [float(v) for v in centre], "lengthsInMeters": True,
            "sourceCameraNames": [c["Name"] for c in cameras],
            "sourceCameraIds": list(range(len(cameras))), "cameras": cameras}


def depth_to_tmiv_levels(depth_m: np.ndarray, valid: np.ndarray, near_m: float) -> np.ndarray:
    """uint16 levels round(65535·near/d) in [1, 65535]; invalid (or ≥ 999 m) → 0."""
    depth = np.asarray(depth_m, np.float64)
    ok = np.asarray(valid, bool) & np.isfinite(depth) & (depth > 0) & (depth < MAX_DEPTH_M)
    levels = np.zeros(depth.shape, np.uint16)
    levels[ok] = np.clip(np.round(65535.0 * near_m / depth[ok]), 1, 65535).astype(np.uint16)
    return levels
