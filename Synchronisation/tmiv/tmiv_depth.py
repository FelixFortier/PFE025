"""tmiv_depth.py – block 5.4: the stabilised depth (model grid) → TMIV depth videos.

Upsampling, per texture pixel (centre i + 0.5): texture pixel → source frame (Suometry: + the eye's
first row) → model grid through the model record. Then, on the 4 nearest grid pixels:
- all valid and within 10 % of each other: bilinear in INVERSE depth (always inside their
  min/max, so no overshoot);
- otherwise (a depth edge or an invalid neighbour): the nearest grid pixel, valid or not.
Panorama grids that span 360° wrap: the last column's right neighbour is the first column.
The lookup (indices, weights) is built once per camera and reused for every tick.
Output: Y = round(65535·near/d) as uint16 little endian (0 = invalid), U = V = 32768.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from shared.image_preparation import ImagePreparationRecord
from tmiv.tmiv_conventions import depth_to_tmiv_levels

EDGE_RATIO = 1.10


@dataclass
class DepthUpsampler:
    texture_size: tuple[int, int]            # (W, H)
    corners: np.ndarray                      # (4, N) flat grid indices of the 4 neighbours
    weights: np.ndarray                      # (4, N) bilinear weights
    nearest: np.ndarray                      # (N,) flat grid index of the nearest grid pixel
    inside: np.ndarray                       # (N,) the texture pixel falls on the grid

    @classmethod
    def build(cls, model_record: ImagePreparationRecord, texture_size: tuple[int, int],
              eye_top_row: int = 0, wraps: bool = False, scale: float = 1.0) -> "DepthUpsampler":
        """texture_size: the EXPORTED size (full texture size × scale)."""
        width, height = texture_size
        grid_w, grid_h = model_record.output_size
        u, v = np.meshgrid((np.arange(width, dtype=np.float64) + 0.5) / scale,
                           (np.arange(height, dtype=np.float64) + 0.5) / scale)
        source = np.stack([u.ravel(), v.ravel() + eye_top_row], axis=1)
        grid = model_record.source_to_output_pixel(source) - 0.5            # grid pixel k centred at k
        x, y = grid[:, 0], grid[:, 1]
        x0, y0 = np.floor(x), np.floor(y)
        fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
        x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
        if wraps:
            columns = [x0 % grid_w, (x0 + 1) % grid_w]
            inside = (y >= -0.5) & (y <= grid_h - 0.5)
        else:
            columns = [np.clip(x0, 0, grid_w - 1), np.clip(x0 + 1, 0, grid_w - 1)]
            inside = (x >= -0.5) & (x <= grid_w - 0.5) & (y >= -0.5) & (y <= grid_h - 0.5)
        rows = [np.clip(y0, 0, grid_h - 1), np.clip(y0 + 1, 0, grid_h - 1)]
        corners = np.stack([rows[0] * grid_w + columns[0], rows[0] * grid_w + columns[1],
                            rows[1] * grid_w + columns[0], rows[1] * grid_w + columns[1]]).astype(np.int32)
        weights = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]).astype(np.float32)
        nearest = corners[np.argmax(weights, axis=0), np.arange(corners.shape[1])]
        return cls((width, height), corners, weights, nearest, inside)

    def __call__(self, depth: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(h, w) model-grid depth + valid → (H, W) texture-size depth + valid."""
        flat_depth = np.asarray(depth, np.float32).ravel()
        flat_valid = np.asarray(valid, bool).ravel() & np.isfinite(flat_depth) & (flat_depth > 0)
        values = flat_depth[self.corners]                                   # (4, N)
        ok = flat_valid[self.corners]
        all_ok = ok.all(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            smooth = all_ok & (values.max(axis=0) <= EDGE_RATIO * values.min(axis=0))
            inverse = np.sum(self.weights / values, axis=0)
            out = np.where(smooth, 1.0 / inverse, flat_depth[self.nearest]).astype(np.float32)
        out_valid = np.where(smooth, True, flat_valid[self.nearest]) & self.inside
        width, height = self.texture_size
        return out.reshape(height, width), out_valid.reshape(height, width)


def write_depth_video(depth: np.ndarray, valid: np.ndarray, upsampler: DepthUpsampler, near_m: float, path: Path,
                      progress: Callable[[int, str], None] | None = None,
                      cancelled: Callable[[], bool] = lambda: False) -> dict:
    """(S, h, w) depth per tick → `path` (yuv420p16le), one frame per tick, streamed."""
    width, height = upsampler.texture_size
    chroma = np.full(2 * (height // 2) * (width // 2), 32768, "<u2").tobytes()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    clipped = invalid = 0
    with open(partial, "wb") as out:
        for t in range(len(depth)):
            if cancelled():
                out.close()
                partial.unlink(missing_ok=True)
                raise InterruptedError("cancelled")
            full, ok = upsampler(depth[t], valid[t])
            levels = depth_to_tmiv_levels(full, ok, near_m)
            clipped += int(np.sum(ok & (full < near_m)))
            invalid += int(np.sum(levels == 0))
            out.write(levels.astype("<u2").tobytes())
            out.write(chroma)
            if progress and (t % 10 == 0 or t == len(depth) - 1):
                progress(int(100 * (t + 1) / len(depth)), f"depth frame {t + 1}/{len(depth)}")
    partial.replace(path)
    pixels = len(depth) * width * height
    return {"frames": int(len(depth)), "near_m": float(near_m), "closer_than_near": clipped / pixels,
            "invalid": invalid / pixels, "bytes": path.stat().st_size}
