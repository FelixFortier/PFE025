"""tmiv_textures.py – block 5.3: the recording's I420 frames → TMIV texture videos.

One output frame per tick (a repeated tick repeats its frame), written frame by frame. Each frame
is first turned the way the current config stores frames (OLD-RECORDING COMPAT: 180° when the
recording's flip differs), then:
- Ottica with a lens profile: UNDISTORTED with the same maps as the depth preparation (TMIV has
  no lens distortion; the rig intrinsics are the undistorted K). Y uses the maps as they are,
  U/V use them resampled at the chroma sample centres;
- Suometry: one eye cropped (even row offset);
- others: copied as is (no colour conversion: I420 in, I420 out).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from recording_files.recording_folder import RawI420Video

NEUTRAL_CHROMA = 128


def chroma_maps(map_x: np.ndarray, map_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Full-resolution remap maps (OpenCV convention: pixel i at i) → maps for the half-size U/V
    planes. Chroma sample j sits at full-resolution position 2j + 0.5."""
    height, width = map_x.shape
    size = (width // 2, height // 2)
    sample = lambda m: cv2.resize(m, size, interpolation=cv2.INTER_LINEAR)   # reads at 2j + 0.5
    return (sample(map_x) - 0.5) / 2, (sample(map_y) - 0.5) / 2


def texture_frame(planes: tuple[np.ndarray, np.ndarray, np.ndarray], turn: bool,
                  maps: tuple[np.ndarray, np.ndarray] | None,
                  chroma: tuple[np.ndarray, np.ndarray] | None,
                  eye_rows: tuple[int, int] | None, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y, u, v = planes
    if turn:
        y, u, v = (np.ascontiguousarray(p[::-1, ::-1]) for p in (y, u, v))
    if maps is not None:
        y = cv2.remap(y, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        u, v = (cv2.remap(p, *chroma, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=NEUTRAL_CHROMA)
                for p in (u, v))
    if eye_rows is not None:
        top, bottom = eye_rows
        if top % 2 or bottom % 2:
            raise ValueError(f"eye rows {eye_rows} must be even to crop the chroma planes")
        y, u, v = y[top:bottom], u[top // 2:bottom // 2], v[top // 2:bottom // 2]
    if scale != 1.0:                         # area average (box filter for 1/2, 1/4: no seam issue)
        shrink = lambda p: cv2.resize(p, (int(round(p.shape[1] * scale)), int(round(p.shape[0] * scale))),
                                      interpolation=cv2.INTER_AREA)
        y, u, v = shrink(y), shrink(u), shrink(v)
    return y, u, v


def write_texture_video(video: RawI420Video, frame_indices: np.ndarray, path: Path, turn: bool,
                        undistortion_maps: tuple[np.ndarray, np.ndarray] | None,
                        eye_rows: tuple[int, int] | None, expected_size: tuple[int, int],
                        progress: Callable[[int, str], None] | None = None,
                        cancelled: Callable[[], bool] = lambda: False, scale: float = 1.0) -> dict:
    """Writes `path` (yuv420p, 8 bit), one frame per entry of frame_indices. Returns a small record."""
    chroma = chroma_maps(*undistortion_maps) if undistortion_maps is not None else None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with open(partial, "wb") as out:
        for n, index in enumerate(frame_indices):
            if cancelled():
                out.close()
                partial.unlink(missing_ok=True)
                raise InterruptedError("cancelled")
            y, u, v = texture_frame(video.read_planes(int(index)), turn, undistortion_maps, chroma, eye_rows, scale)
            if (y.shape[1], y.shape[0]) != tuple(expected_size):
                raise ValueError(f"texture frame is {y.shape[1]}x{y.shape[0]}, the rig says "
                                 f"{expected_size[0]}x{expected_size[1]}")
            out.write(y.tobytes())
            out.write(u.tobytes())
            out.write(v.tobytes())
            if progress and (n % 10 == 0 or n == len(frame_indices) - 1):
                progress(int(100 * (n + 1) / len(frame_indices)), f"texture frame {n + 1}/{len(frame_indices)}")
    partial.replace(path)
    return {"frames": int(len(frame_indices)), "turned": bool(turn), "undistorted": undistortion_maps is not None,
            "eye_rows": list(eye_rows) if eye_rows else None, "scale": scale, "bytes": path.stat().st_size}
