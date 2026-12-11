"""depth_fit.py – 4.6 reference depth and 4.7 global scale fit per camera (plain numpy).

Reference = the calibration depth (block 2) × the rig's to_metres, moved onto the depth model's
grid through both preparation records (nearest pixel: no blending across depth edges).
Fit = one factor k per camera, metres ≈ k × model depth, on pixels that are static (look like the
calibration still) and stable (model depth steady over ±2 frames).
DEFERRED (spec 4.6): the block-2 agreement weight (None = 1) and the floor anchor.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from shared.image_preparation import ImagePreparationRecord

EDGE_JUMP = 0.05                 # 3×3 neighbourhood depth spread above this (relative) = depth edge
NCC_WINDOW = 7
NCC_STATIC = 0.9
FLAT_STD = 4.0                   # grey levels: below this both patches are textureless (walls)…
FLAT_MEAN_DIFF = 6.0             # …and static when their brightness also matches
STABLE_RATIO = 0.03              # model depth steady over ±2 frames
HUBER_LOG = 0.05                 # Huber threshold on log(ref / pred) ≈ 5 %
K_RANGE = (0.7, 1.4)
FLATNESS_LIMIT = 0.10
STATIC_FRACTION_MIN = 0.05
SHIFT_WARNING_M = 0.25
TILES = (8, 4)                   # columns × rows for the flatness check
TILE_MIN_WEIGHT = 0.02           # a tile counts when it holds this share of the fit weight
DISTANCE_BINS = (0.0, 3.0, 6.0, 9.0, np.inf)


@dataclass
class ReferenceDepth:
    depth: np.ndarray            # (h, w) float32 metres on the model grid, NaN where unknown
    weight: np.ndarray           # (h, w) float32, 0 = not used
    depth_kind: str
    notes: list[str] = field(default_factory=list)


def resample_to_grid(values: np.ndarray, valid: np.ndarray, from_record: ImagePreparationRecord,
                     to_record: ImagePreparationRecord) -> tuple[np.ndarray, np.ndarray]:
    """A map on `from_record`'s grid → `to_record`'s grid (nearest pixel), through the source frame."""
    width, height = to_record.output_size
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    source = to_record.output_to_source_pixel(np.stack([u.ravel(), v.ravel()], axis=1))
    source *= np.array(from_record.source_size, float) / np.array(to_record.source_size, float)
    grid = from_record.source_to_output_pixel(source)
    column, row = np.floor(grid[:, 0]).astype(int), np.floor(grid[:, 1]).astype(int)
    inside = (column >= 0) & (column < values.shape[1]) & (row >= 0) & (row < values.shape[0])
    out = np.full(width * height, np.nan, np.float32)
    ok = np.zeros(width * height, bool)
    out[inside] = values[row[inside], column[inside]]
    ok[inside] = valid[row[inside], column[inside]]
    return out.reshape(height, width), ok.reshape(height, width)


def depth_edges(depth: np.ndarray) -> np.ndarray:
    """True where the 3×3 neighbourhood spreads by more than EDGE_JUMP (or touches an unknown pixel)."""
    padded = np.pad(depth, 1, constant_values=np.nan)
    h, w = depth.shape
    stack = np.stack([padded[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)])
    with np.errstate(invalid="ignore"):
        spread = (np.max(stack, axis=0) - np.min(stack, axis=0)) / depth
    return ~(spread <= EDGE_JUMP)                       # NaN (unknown neighbour) counts as an edge


def build_reference_depth(calibration_depth: np.ndarray, calibration_valid: np.ndarray,
                          calibration_record: ImagePreparationRecord, to_metres: float, calibration_kind: str,
                          target_record: ImagePreparationRecord, target_kind: str,
                          lat_range_deg: tuple[float, float] | None = None,
                          agreement_weight: np.ndarray | None = None) -> ReferenceDepth:
    if calibration_kind != target_kind:
        raise ValueError(f"the calibration depth is {calibration_kind}, the model gives {target_kind}: "
                         "they can't be compared")
    notes = []
    if calibration_record.undistorted != target_record.undistorted:
        notes.append("the calibration and the depth model frames were not undistorted alike: reference may be off")
    depth, valid = resample_to_grid(calibration_depth.astype(np.float32) * float(to_metres), calibration_valid,
                                    calibration_record, target_record)
    valid &= np.isfinite(depth) & (depth > 0)
    depth[~valid] = np.nan
    weight = (valid & ~depth_edges(depth)).astype(np.float32)
    if agreement_weight is not None:
        weight *= agreement_weight
    if lat_range_deg is not None:                       # ERP: a pixel's area shrinks with cos(latitude)
        height = target_record.output_size[1]
        rows = target_record.output_to_source_pixel(np.stack([np.zeros(height), np.arange(height) + 0.5], 1))[:, 1]
        top, bottom = lat_range_deg
        latitude = np.radians(top - rows / target_record.source_size[1] * (top - bottom))
        weight *= np.clip(np.cos(latitude), 0, None)[:, None].astype(np.float32)
    return ReferenceDepth(depth, weight, target_kind, notes)


def static_pixels(frame_gray: np.ndarray, still_gray: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Pixels that look like the calibration still: 7×7 zero-mean NCC > 0.9, or both patches
    textureless with the same brightness (plain walls, where NCC means nothing)."""
    a, b = frame_gray.astype(np.float32), still_gray.astype(np.float32)
    box = lambda x: cv2.blur(x, (NCC_WINDOW, NCC_WINDOW))
    mean_a, mean_b = box(a), box(b)
    var_a = np.maximum(box(a * a) - mean_a ** 2, 0)
    var_b = np.maximum(box(b * b) - mean_b ** 2, 0)
    covariance = box(a * b) - mean_a * mean_b
    ncc = covariance / np.sqrt(var_a * var_b + 1e-6)
    flat = (var_a < FLAT_STD ** 2) & (var_b < FLAT_STD ** 2) & (np.abs(mean_a - mean_b) < FLAT_MEAN_DIFF)
    return valid & ((ncc > NCC_STATIC) | flat)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])


@dataclass
class DepthScaleFit:
    camera_id: str
    k: float                                  # metres = k × model depth
    shift_m: float                            # ref ≈ a·pred + shift on the inliers (≈ 0 when k alone is enough)
    static_fraction: float
    flatness: float                           # max − min of the tile ratios / k (radial/planar mix-up shows here)
    tile_ratios: list[float | None]           # TILES rows × columns, row by row (None = too little weight)
    k_by_distance: dict[str, tuple[float, int] | None]   # "0-3 m": (k of that band, pixels)
    frames_used: int
    pixels_used: int
    warnings: list[str] = field(default_factory=list)

    def apply(self, prediction: np.ndarray) -> np.ndarray:
        return prediction * np.float32(self.k)

    def to_dict(self) -> dict:
        return asdict(self)


def fit_depth_scale(camera_id: str, reference: np.ndarray, prediction: np.ndarray, weight: np.ndarray,
                    tile: np.ndarray, static_fraction: float, frames_used: int,
                    perspective: bool = False) -> DepthScaleFit:
    """Samples (1-D arrays) of static pixels → k, by a Huber fit on log(ref / pred)."""
    warnings = []
    if len(reference) < 100:
        return DepthScaleFit(camera_id, float("nan"), float("nan"), static_fraction, float("nan"), [], {},
                             frames_used, len(reference), [f"only {len(reference)} usable pixels: no fit"])
    log_ratio = np.log(reference / prediction)
    mu = weighted_median(log_ratio, weight)
    for _ in range(20):
        residual = np.abs(log_ratio - mu)
        huber = np.where(residual <= HUBER_LOG, 1.0, HUBER_LOG / np.maximum(residual, 1e-12))
        mu_new = float(np.sum(weight * huber * log_ratio) / np.sum(weight * huber))
        if abs(mu_new - mu) < 1e-7:
            break
        mu = mu_new
    inliers = np.abs(log_ratio - mu) < 3 * HUBER_LOG          # far outliers (moving people…) out entirely
    mu = float(np.sum(weight[inliers] * log_ratio[inliers]) / np.sum(weight[inliers]))
    k = float(np.exp(mu))

    shift = float("nan")                                      # needs a spread of distances to tell from k
    if np.std(prediction[inliers]) > 0.05 * np.mean(prediction[inliers]):
        sw = np.sqrt(weight[inliers])
        design = np.stack([prediction[inliers], np.ones(inliers.sum())], axis=1) * sw[:, None]
        shift = float(np.linalg.lstsq(design, reference[inliers] * sw, rcond=None)[0][1])

    ratio = reference / (k * prediction)
    total = weight[inliers].sum()
    tile_ratios: list[float | None] = []
    for t in range(TILES[0] * TILES[1]):
        here = (tile == t) & inliers
        tile_ratios.append(weighted_median(ratio[here], weight[here]) if weight[here].sum() >= TILE_MIN_WEIGHT * total
                           else None)
    counted = [r for r in tile_ratios if r is not None]
    flatness = float(max(counted) - min(counted)) if len(counted) >= 2 else float("nan")

    k_by_distance = {}
    for low, high in zip(DISTANCE_BINS[:-1], DISTANCE_BINS[1:]):
        here = (reference >= low) & (reference < high)
        name = f"{low:g}-{high:g} m" if np.isfinite(high) else f"{low:g}+ m"
        k_by_distance[name] = ((weighted_median(reference[here] / prediction[here], weight[here]), int(here.sum()))
                               if here.sum() >= 100 else None)

    if not K_RANGE[0] <= k <= K_RANGE[1]:
        warnings.append(f"scale {k:.2f} is outside [{K_RANGE[0]}, {K_RANGE[1]}]: model or calibration off?")
    if flatness > FLATNESS_LIMIT:
        warnings.append(f"one k leaves {100 * flatness:.0f} % of variation across the image (limit "
                        f"{100 * FLATNESS_LIMIT:.0f} %): {flatness_pattern(tile_ratios, perspective)}")
    if static_fraction < STATIC_FRACTION_MIN:
        warnings.append(f"only {100 * static_fraction:.1f} % of the pixels are static: the fit is weak")
    if np.isfinite(shift) and abs(shift) > SHIFT_WARNING_M:
        warnings.append(f"a depth shift of {shift:+.2f} m fits better than a scale alone")
    return DepthScaleFit(camera_id, k, shift, static_fraction, flatness, tile_ratios, k_by_distance,
                         frames_used, len(reference), warnings)


def tile_index(height: int, width: int) -> np.ndarray:
    columns, rows = TILES
    return (np.arange(height)[:, None] * rows // height) * columns + (np.arange(width)[None, :] * columns // width)


def flatness_pattern(tile_ratios: list[float | None], perspective: bool) -> str:
    """Where the tile ratios differ: upper vs lower half, and (perspective) centre vs edges, the
    pattern of a radial/planar mix-up."""
    columns, rows = TILES
    grid = np.array([np.nan if r is None else r for r in tile_ratios], float).reshape(rows, columns)
    upper, lower = np.nanmedian(grid[: rows // 2]), np.nanmedian(grid[rows // 2:])
    text = f"upper half {100 * (upper - 1):+.0f} %, lower half {100 * (lower - 1):+.0f} %"
    if perspective:
        centre = np.zeros_like(grid, bool)
        centre[1:-1, 2:-2] = True
        inner, outer = np.nanmedian(grid[centre]), np.nanmedian(grid[~centre])
        text += f", centre {100 * (inner - 1):+.0f} %, edges {100 * (outer - 1):+.0f} %"
        if abs(inner - outer) > max(0.05, abs(upper - lower)):
            text += ": centre vs edges, the pattern of a radial/planar mix-up or a lens problem"
    return text
