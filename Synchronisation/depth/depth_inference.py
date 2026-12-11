"""depth_inference.py – 4.4/4.5 helpers: chunks of a clip and joining video-model chunks.

Clips of any length: the model runners load every frame of a call into memory (VDA also holds
all its output), so a long clip is run in chunks.
- Single-image models (DAP): plain chunks; each call reloads the weights, so chunks are large.
- Video models (VDA): consecutive chunks overlap by `overlap` frames (VDA's own window is 32).
  The overlap frames exist in both chunks; the new chunk is scaled by the median depth ratio
  on them (a chunk's scale can drift a little) and only its frames after the overlap are kept.
"""
from __future__ import annotations

import numpy as np

IMAGE_MODEL_CHUNK = 300            # DAP: 300 × 1024×512 inputs ≈ 0.5 GB in the runner
VIDEO_MODEL_CHUNK = 300            # VDA: 300 × 1280×720 frames ≈ 0.8 GB + 1.1 GB output in the runner
VIDEO_MODEL_OVERLAP = 32
OVERLAP_RATIO_WARNING = 0.10       # a chunk whose scale jumps by more than this is reported


def plan_chunks(frame_count: int, chunk: int, overlap: int = 0) -> list[tuple[int, int]]:
    """[(start, end)) covering 0..frame_count; consecutive chunks share `overlap` frames."""
    if chunk <= overlap:
        raise ValueError("a chunk must be longer than the overlap")
    chunks, start = [], 0
    while True:
        end = min(frame_count, start + chunk)
        chunks.append((start, end))
        if end >= frame_count:
            return chunks
        start = end - overlap


def overlap_ratio(kept: np.ndarray, new: np.ndarray, valid: np.ndarray) -> float | None:
    """Median of kept / new on the frames both chunks computed (valid, finite, positive pixels);
    None when fewer than 1 % of the pixels can be compared."""
    kept, new = np.asarray(kept, np.float32), np.asarray(new, np.float32)
    usable = valid & np.isfinite(kept) & np.isfinite(new) & (kept > 0) & (new > 0)
    if usable.sum() < 0.01 * usable.size:
        return None
    return float(np.median(kept[usable] / new[usable]))
