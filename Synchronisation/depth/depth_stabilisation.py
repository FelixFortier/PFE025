"""depth_stabilisation.py – 4.8: one steady depth per frame (plain numpy / OpenCV).

Static background → its fixed depth B (no flicker); moving things → the model's depth of that
frame, rescaled by the frame's own factor k_t. Works on clips of any length: the background is
built from at most BACKGROUND_SAMPLES frames spread over the clip, then the frames are read one
at a time (moving masks go to a packed scratch array, on disk for real runs).

Passes:
1. background texture = per-pixel median luma of the sampled frames; B = per-pixel median of
   k·pred over the samples where the pixel is static (≥ MIN_STATIC_SAMPLES), else the
   calibration reference, else unknown (that pixel always takes the frame's own depth);
2. each frame: static = like the background texture (same rule as the fit), k_t = k × median
   B / (k·pred) on static pixels (k when < 2 % static), moving mask (speckles removed, dilated);
3. k_t: 5-frame median then EMA (α 0.3); moving = moving in any of the frames t−2..t+2
   (hysteresis); a soft border blends k_t·pred into B; single-image models (DAP) take the median
   of 3 frames on moving pixels.
Known limit: a thing standing still for most of the clip becomes background.
"""
from __future__ import annotations

import warnings
from typing import Callable

import cv2
import numpy as np

from depth.depth_fit import static_pixels

BACKGROUND_SAMPLES = 50
MIN_STATIC_SAMPLES = 3
STATIC_FALLBACK = 0.02
K_MEDIAN = 5
K_EMA = 0.3
HYSTERESIS = 2                     # frames on each side (a window of 5)
DILATE_FRACTION = 0.01             # dilation radius = 1 % of the grid width
SOFT_BORDER_FRACTION = 0.01        # blur of the blend weight


def smooth_scales(k_raw: np.ndarray) -> np.ndarray:
    """5-frame running median, then an EMA (α 0.3)."""
    half = K_MEDIAN // 2
    padded = np.pad(k_raw, half, mode="edge")
    median = np.array([np.median(padded[i:i + K_MEDIAN]) for i in range(len(k_raw))])
    out = np.empty_like(median)
    for i, value in enumerate(median):
        out[i] = value if i == 0 else K_EMA * value + (1 - K_EMA) * out[i - 1]
    return out


def _disk(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def stabilise(read_gray: Callable[[int], np.ndarray], depth: np.ndarray, valid: np.ndarray, k: float,
              reference: np.ndarray | None, single_image_model: bool, out_depth: np.ndarray, out_valid: np.ndarray,
              frame_of_row: np.ndarray, moving_store: np.ndarray | None = None,
              progress: Callable[[int, str], None] | None = None,
              cancelled: Callable[[], bool] = lambda: False) -> dict:
    """depth/valid: (N, h, w) raw model depth of the inferred frames; read_gray(i): frame i's luma
    on the same grid; out_*: (S, h, w), row r ← frame frame_of_row[r]; moving_store: (N, h, ⌈w/8⌉)
    uint8 scratch (None = in memory). Returns the stats for depth_fit.json."""
    count, height, width = depth.shape
    progress = progress or (lambda pct, msg: None)

    def check():
        if cancelled():
            raise InterruptedError("cancelled")

    # ── pass 1: background texture and background depth B ──
    picked = np.unique(np.linspace(0, count - 1, min(count, BACKGROUND_SAMPLES)).round().astype(int))
    grays = np.stack([read_gray(int(i)) for i in picked])
    background_gray = np.median(grays, axis=0).astype(np.uint8)
    samples = np.full((len(picked), height, width), np.nan, np.float32)
    for n, i in enumerate(picked):
        check()
        static = static_pixels(grays[n], background_gray, valid[i])
        samples[n][static] = k * np.asarray(depth[i], np.float32)[static]
    del grays
    static_count = np.sum(np.isfinite(samples), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN pixels: never static
        background = np.nanmedian(samples, axis=0).astype(np.float32)
    del samples
    background[static_count < MIN_STATIC_SAMPLES] = np.nan
    never_static = ~np.isfinite(background)
    if reference is not None:
        background = np.where(never_static, reference, background)
    progress(10, "background built")

    # ── pass 2: k_t and raw moving masks ──
    moving_store = moving_store if moving_store is not None else np.zeros((count, height, (width + 7) // 8), np.uint8)
    k_raw = np.empty(count)
    static_share = np.empty(count)
    for i in range(count):
        check()
        prediction = np.asarray(depth[i], np.float32)
        here = np.asarray(valid[i]) & np.isfinite(background)
        static = static_pixels(read_gray(i), background_gray, here)
        static_share[i] = static.sum() / max(1, here.sum())
        k_raw[i] = (k * float(np.median(background[static] / (k * prediction[static])))
                    if static_share[i] >= STATIC_FALLBACK else k)
        moving = cv2.morphologyEx((np.asarray(valid[i]) & ~static).astype(np.uint8), cv2.MORPH_OPEN, _disk(1))
        moving = cv2.dilate(moving, _disk(max(1, round(DILATE_FRACTION * width))))
        moving_store[i] = np.packbits(moving.astype(bool), axis=1)
        progress(10 + int(45 * (i + 1) / count), f"frame {i + 1}/{count}: scale and moving pixels")
    k_t = smooth_scales(k_raw)

    # ── pass 3: compose ──
    rows_of_frame = [np.nonzero(frame_of_row == i)[0] for i in range(count)]
    blur = 2 * max(1, round(SOFT_BORDER_FRACTION * width)) + 1
    moving_share = np.empty(count)
    for i in range(count):
        check()
        window = range(max(0, i - HYSTERESIS), min(count, i + HYSTERESIS + 1))
        moving = np.zeros((height, width), bool)
        for n in window:
            moving |= np.unpackbits(moving_store[n], axis=1, count=width).astype(bool)
        blend = cv2.GaussianBlur(moving.astype(np.float32), (blur, blur), 0)   # soft border from real movers only
        frame_valid_mask = np.asarray(valid[i])
        moving_share[i] = (moving & frame_valid_mask).sum() / max(1, frame_valid_mask.sum())   # real movers only
        moving |= never_static
        blend[never_static] = 1.0
        frame_depth = k_t[i] * np.asarray(depth[i], np.float32)
        if single_image_model:
            neighbours = [k_t[n] * np.asarray(depth[n], np.float32) for n in (i - 1, i, i + 1) if 0 <= n < count]
            frame_depth = np.where(moving, np.median(np.stack(neighbours), axis=0), frame_depth)
        frame_valid = np.asarray(valid[i]) & np.isfinite(frame_depth) & (frame_depth > 0)
        composed = np.where(blend > 0, blend * frame_depth + (1 - blend) * np.nan_to_num(background),
                            background)
        composed = np.where(np.isfinite(background), composed, frame_depth)
        ok = np.where(blend >= 0.5, frame_valid, np.isfinite(background) & np.asarray(valid[i]))
        composed[~ok] = 0
        out_depth[rows_of_frame[i]] = composed.astype(np.float16)
        out_valid[rows_of_frame[i]] = ok
        progress(55 + int(45 * (i + 1) / count), f"frame {i + 1}/{count}: composed")
    return {"k": float(k), "k_t_min": float(k_t.min()), "k_t_median": float(np.median(k_t)),
            "k_t_max": float(k_t.max()), "fallback_frames": int(np.sum(static_share < STATIC_FALLBACK)),
            "static_share_median": float(np.median(static_share)), "moving_share_median": float(np.median(moving_share)),
            "moving_share_max": float(moving_share.max()), "never_static_share": float(never_static.mean()),
            "frames": int(count), "rows": int(len(frame_of_row)), "k_t": [round(float(v), 5) for v in k_t]}
