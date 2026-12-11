"""
alignment_maths.py – block 3 maths as plain numpy functions (pipeline_plan.md section F §4).

Frames:
    Ottica group  (VGGT units)      X_c
    reference     (PanoVGGT units)  X_ref = s_g·R_g·X_c + t_g          (Sim3, from the picks)
    metric        (metres)          k·X_ref                            (k from the tape measurements)
    world         (metres)          R_L·(k·X_ref − O)                  (levelling; O = origin camera centre, metric)
World axes: x forward (the origin camera's heading, made horizontal), y left, z up.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from shared.geometry import unproject_erp, unproject_perspective

COLLINEAR_RATIO = 0.01          # 2nd / 1st singular value of the centred points below this = on a line
COPLANAR_RATIO = 0.05           # 3rd / 1st below this = nearly on a plane (warn: the fit is less constrained)
OUTLIER_FACTOR = 3.0            # a pick residual above 3× the median is flagged…
OUTLIER_MIN_PCT = 1.0           # …if it is also above 1 % (else a near-perfect fit flags its least-perfect point)
DEPTH_EDGE_JUMP = 0.05          # a pixel of the 5×5 around a click off the local surface by > 5 % = a depth edge
FLAT_SURFACE_ERROR = 0.002      # all pixels within 0.2 % of the fitted plane = one flat surface (else a junction)
FLOOR_ALIGNMENT = 0.9           # normal·up above this = horizontal surface


# ── picks ────────────────────────────────────────────────────────────────────

def point_at_model_pixel(depth: np.ndarray, valid: np.ndarray, uv_model: tuple[float, float], projection: str,
                         intrinsics: dict | None, lat_range_deg: tuple[float, float] | None,
                         camera_to_world: np.ndarray) -> tuple[np.ndarray | None, str]:
    """A click (pixel centres on the model grid) → its 3D point in group units, or (None, reason).

    The ray goes through the exact click position. Clicks on invalid pixels or on depth edges are
    refused; elsewhere the depth is read AT the click from the flat surface fitted around it
    (local_surface_fit). Section F said "nearest-pixel depth": on surfaces seen at a steep angle that
    was off by up to 5 % of the distance (synthetic-room test, 2026-12-10); the fit is exact on flat
    surfaces, and edges are refused anyway.
    """
    height, width = depth.shape
    u, v = float(uv_model[0]), float(uv_model[1])
    column, row = int(np.floor(u)), int(np.floor(v))
    if not (0 <= column < width and 0 <= row < height):
        return None, "outside the image"
    if not valid[row, column] or not np.isfinite(depth[row, column]) or depth[row, column] <= 0:
        return None, "no valid depth there (masked: clock, black band, base, …)"

    def rays_at(pixels):
        if projection == "perspective":
            return unproject_perspective(pixels, intrinsics)          # z = 1: the depth is planar
        return unproject_erp(pixels, width, height, lat_range_deg or (90.0, -90.0))   # unit: the depth is radial

    surface, flat = local_surface_fit(depth, row, column, rays_at)
    if surface is None:
        return None, "on a depth edge (the depth jumps there): click a point on a flat surface"
    ray = rays_at([[u, v]])[0]
    inverse_depth = float(surface @ ray) if flat else bilinear_inverse_depth(depth, u, v)
    click_depth = 1.0 / inverse_depth if inverse_depth > 0 else float(depth[row, column])
    point_camera = ray * click_depth
    rotation, translation = camera_to_world[:3, :3], camera_to_world[:3, 3]
    return rotation @ point_camera + translation, ""


def local_surface_fit(depth: np.ndarray, row: int, column: int, rays_at, radius: int = 2
                      ) -> tuple[np.ndarray | None, bool]:
    """(q, flat): the surface around (row, column) as a 3-vector q with 1/depth = q·ray, and whether
    the window is ONE flat surface (else a junction, e.g. a room corner: the caller then interpolates
    between the 4 nearest pixels instead). q is None at a depth EDGE (the depth jumps nearby).

    For a plane n·X = d seen along ray r (depth measured so that X = depth·r), depth = d / (n·r),
    so 1/depth = (n/d)·r EXACTLY: for perspective (planar depth, r = (x, y, 1)) and equirect
    (radial depth, r a unit ray), at any viewing angle. Pixels of the 5×5 window off the fitted
    plane by more than DEPTH_EDGE_JUMP mean an edge. A wall junction (room corner) only bends the
    surface slightly and passes; an object in front of a wall jumps."""
    top, left = max(0, row - radius), max(0, column - radius)
    window = depth[top:row + radius + 1, left:column + radius + 1].astype(np.float64)
    rows, columns = np.mgrid[top:top + window.shape[0], left:left + window.shape[1]]
    good = np.isfinite(window) & (window > 0)
    if good.sum() < 6:
        centre_ray = rays_at([[column + 0.5, row + 0.5]])[0]
        return centre_ray / (depth[row, column] * (centre_ray @ centre_ray)), False   # q·ray = 1/depth at the centre
    rays = rays_at(np.stack([columns[good] + 0.5, rows[good] + 0.5], axis=1))
    inverse = 1.0 / window[good]
    surface = np.linalg.lstsq(rays, inverse, rcond=None)[0]
    relative_error = np.abs(rays @ surface - inverse) / inverse
    if relative_error.max() > DEPTH_EDGE_JUMP:
        return None, False
    return surface, bool(relative_error.max() <= FLAT_SURFACE_ERROR)


def bilinear_inverse_depth(depth: np.ndarray, u: float, v: float) -> float:
    """1/depth interpolated between the 4 pixel centres around (u, v) (pixel-centre coordinates)."""
    height, width = depth.shape
    x, y = np.clip(u - 0.5, 0, width - 1), np.clip(v - 0.5, 0, height - 1)
    x0, y0 = min(int(np.floor(x)), width - 2) if width > 1 else 0, min(int(np.floor(y)), height - 2) if height > 1 else 0
    fx, fy = x - x0, y - y0
    patch = 1.0 / depth[y0:y0 + 2, x0:x0 + 2].astype(np.float64)
    if patch.shape != (2, 2) or not np.all(np.isfinite(patch)):
        return 1.0 / float(depth[int(round(y)), int(round(x))])
    return float((patch[0, 0] * (1 - fx) + patch[0, 1] * fx) * (1 - fy) + (patch[1, 0] * (1 - fx) + patch[1, 1] * fx) * fy)


def point_configuration_problems(points: np.ndarray) -> tuple[bool, list[str]]:
    """(usable, warnings): ≥ 3 points, not on one line (refused); nearly on one plane (warned)."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    if len(points) < 3:
        return False, [f"{len(points)} point(s): at least 3 are needed"]
    singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    if singular[0] == 0 or singular[1] / singular[0] < COLLINEAR_RATIO:
        return False, ["the points lie on one line: pick points spread in width, height and depth"]
    warnings = []
    if singular[2] / singular[0] < COPLANAR_RATIO:
        warnings.append("the points lie nearly on one plane: add points at other heights/depths for a firmer fit")
    return True, warnings


# ── Sim3 / rigid fits ────────────────────────────────────────────────────────

def umeyama_alignment(source: np.ndarray, target: np.ndarray, with_scale: bool = True
                      ) -> tuple[float, np.ndarray, np.ndarray]:
    """(s, R, t) minimising Σ‖target − (s·R·source + t)‖² (Umeyama 1991), R a proper rotation
    (the reflection guard: a mirrored solution is turned into the best proper rotation)."""
    source = np.asarray(source, np.float64).reshape(-1, 3)
    target = np.asarray(target, np.float64).reshape(-1, 3)
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    source_centred, target_centred = source - source_mean, target - target_mean
    covariance = target_centred.T @ source_centred / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1.0
    rotation = u @ sign @ vt
    if with_scale:
        source_variance = (source_centred ** 2).sum() / len(source)
        scale = float(np.trace(np.diag(singular) @ sign) / source_variance)
    else:
        scale = 1.0
    translation = target_mean - scale * rotation @ source_mean
    return scale, rotation, translation


def apply_similarity(points: np.ndarray, scale: float, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return scale * np.asarray(points) @ np.asarray(rotation).T + translation


def flag_outliers(residuals: dict[str, float]) -> list[str]:
    if not residuals:
        return []
    median = float(np.median(list(residuals.values())))
    return [label for label, value in residuals.items() if value > max(OUTLIER_FACTOR * median, OUTLIER_MIN_PCT)]


def icp_rigid(source: np.ndarray, target: np.ndarray, max_distance: float, iterations: int = 30,
              tolerance: float = 1e-7) -> tuple[np.ndarray, np.ndarray, dict]:
    """Point-to-point ICP, rigid (scale fixed), pairs farther than max_distance ignored.
    Returns R_i, t_i (target ≈ R_i·source + t_i) and a summary {rms_before, rms_after, inlier_fraction, iterations}."""
    source = np.asarray(source, np.float32).reshape(-1, 3)
    target = np.asarray(target, np.float32).reshape(-1, 3)
    index = cv2.flann_Index(target, dict(algorithm=1, trees=4))
    rotation_total, translation_total = np.eye(3), np.zeros(3)
    current = source.astype(np.float64)
    summary = {"rms_before": None, "rms_after": None, "inlier_fraction": 0.0, "iterations": 0}
    previous_rms = None
    for iteration in range(iterations):
        neighbours, squared = index.knnSearch(current.astype(np.float32), 1, params=dict(checks=32))
        distances = np.sqrt(squared.ravel())
        keep = distances < max_distance
        if keep.sum() < 3:
            break
        rms = float(np.sqrt(np.mean(distances[keep] ** 2)))
        if summary["rms_before"] is None:
            summary["rms_before"] = rms
        summary.update(rms_after=rms, inlier_fraction=float(keep.mean()), iterations=iteration + 1)
        if previous_rms is not None and abs(previous_rms - rms) < tolerance:
            break
        previous_rms = rms
        _, rotation, translation = umeyama_alignment(current[keep], target[neighbours.ravel()[keep]], with_scale=False)
        current = current @ rotation.T + translation
        rotation_total = rotation @ rotation_total
        translation_total = rotation @ translation_total + translation
    return rotation_total, translation_total, summary


# ── metric scale ─────────────────────────────────────────────────────────────

def metric_scale(measured_metres: list[float], model_distances: list[float]) -> tuple[float, float]:
    """k = exp(mean log(Dᵢ/dᵢ)) over the FIT measurements, and the median ratio as a cross-check."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.asarray(measured_metres, np.float64) / np.asarray(model_distances, np.float64)
    if len(ratios) == 0 or np.any(~np.isfinite(ratios)) or np.any(ratios <= 0):
        raise ValueError("every measurement needs a positive tape distance and two distinct points")
    return float(np.exp(np.mean(np.log(ratios)))), float(np.median(ratios))


def measurement_deviation(scale: float, model_distance: float, measured_metres: float) -> float:
    """(k·d − D) / D, as a fraction."""
    return (scale * model_distance - measured_metres) / measured_metres


# ── floor ────────────────────────────────────────────────────────────────────

@dataclass
class PlaneCandidate:
    normal: np.ndarray          # unit, oriented with normal·up > 0
    offset: float               # normal·x + offset = 0 (metric reference frame)
    inlier_count: int
    below_cameras: bool         # every reference camera is above it
    source: str                 # "ransac" | "clicks"

    def height_of(self, point: np.ndarray) -> float:
        return float(self.normal @ np.asarray(point) + self.offset)


def fit_plane(points: np.ndarray) -> tuple[np.ndarray, float]:
    points = np.asarray(points, np.float64).reshape(-1, 3)
    centre = points.mean(axis=0)
    normal = np.linalg.svd(points - centre, full_matrices=False)[2][2]     # not N×N: N can be 100 000s
    return normal, float(-normal @ centre)


def orient_plane(normal: np.ndarray, offset: float, up: np.ndarray) -> tuple[np.ndarray, float]:
    return (normal, offset) if normal @ up >= 0 else (-normal, -offset)


def find_planes(points: np.ndarray, threshold: float, max_planes: int = 6, min_fraction: float = 0.02,
                hypotheses: int = 400, seed: int = 0) -> list[tuple[np.ndarray, float, int]]:
    """Sequential RANSAC: the biggest plane, remove its inliers, repeat. → [(normal, offset, inliers)]."""
    rng = np.random.default_rng(seed)
    remaining = np.asarray(points, np.float64).reshape(-1, 3)
    total, planes = len(remaining), []
    while len(planes) < max_planes and len(remaining) >= max(3, min_fraction * total):
        sample = remaining[rng.choice(len(remaining), min(len(remaining), 20000), replace=False)]
        triples = sample[rng.integers(0, len(sample), (hypotheses, 3))]
        normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        good = lengths > 1e-12
        if not good.any():
            break
        normals, triples = normals[good] / lengths[good, None], triples[good]
        offsets = -np.einsum("ij,ij->i", normals, triples[:, 0])
        counts = (np.abs(sample @ normals.T + offsets) < threshold).sum(axis=0)
        best = int(np.argmax(counts))
        inliers = np.abs(remaining @ normals[best] + offsets[best]) < threshold
        if inliers.sum() < min_fraction * total:
            break
        normal, offset = fit_plane(remaining[inliers])                     # refine on all its inliers
        inliers = np.abs(remaining @ normal + offset) < threshold
        planes.append((normal, offset, int(inliers.sum())))
        remaining = remaining[~inliers]
    return planes


def floor_candidates(points_metric: np.ndarray, camera_centres_metric: np.ndarray, up: np.ndarray,
                     threshold: float = 0.03) -> list[PlaneCandidate]:
    """Planes of the metric reference cloud; floor-like ones first (horizontal and below every
    camera), biggest first."""
    up = np.asarray(up, np.float64) / np.linalg.norm(up)
    candidates = []
    for normal, offset, inliers in find_planes(points_metric, threshold):
        normal, offset = orient_plane(normal, offset, up)
        below = bool(np.all(camera_centres_metric @ normal + offset > 0))
        candidates.append(PlaneCandidate(normal, offset, inliers, below, "ransac"))
    return sorted(candidates, key=lambda c: (not (c.normal @ up > FLOOR_ALIGNMENT and c.below_cameras), -c.inlier_count))


def levelling_rotation(floor_normal: np.ndarray, forward: np.ndarray) -> np.ndarray:
    """R_L: rows = world x (forward, made horizontal), y (left), z (up = the floor normal)."""
    z = np.asarray(floor_normal, np.float64) / np.linalg.norm(floor_normal)
    x = np.asarray(forward, np.float64) - (np.asarray(forward) @ z) * z
    if np.linalg.norm(x) < 1e-6:
        raise ValueError("the origin camera looks straight up or down: its heading can't define +x")
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def compose_world_pose(camera_to_group: np.ndarray, sim3_scale: float, sim3_rotation: np.ndarray,
                       sim3_translation: np.ndarray, metres_per_unit: float, levelling: np.ndarray,
                       origin_metric: np.ndarray) -> np.ndarray:
    """Camera → world (metres): R_w = R_L·R_g·R_c, C_w = R_L·(k·(s_g·R_g·C_c + t_g) − O)."""
    rotation = levelling @ sim3_rotation @ camera_to_group[:3, :3]
    centre_reference = sim3_scale * sim3_rotation @ camera_to_group[:3, 3] + sim3_translation
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = levelling @ (metres_per_unit * centre_reference - origin_metric)
    return pose


# ── files ────────────────────────────────────────────────────────────────────

def write_ply(path, points: np.ndarray, colours_rgb: np.ndarray) -> None:
    """Binary little-endian PLY: float32 x y z + uint8 red green blue."""
    points = np.asarray(points, np.float32).reshape(-1, 3)
    colours = np.asarray(colours_rgb, np.uint8).reshape(-1, 3)
    records = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                           ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    records["x"], records["y"], records["z"] = points.T
    records["red"], records["green"], records["blue"] = colours.T
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as file:
        file.write(header.encode("ascii"))
        file.write(records.tobytes())
