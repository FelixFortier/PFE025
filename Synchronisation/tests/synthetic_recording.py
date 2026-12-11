"""synthetic_recording.py – tiny recordings written by the REAL RecordingFileWriter (test helper).

Every camera produces frames at its own rate; snapshots are taken at `snapshot_rate`. A snapshot
gets the camera's newest frame (same frame again → `repeated_same_frame`), or nothing for the
rows listed in `missing` (→ `repeated_missing`). Frame number n is written into the top-left
8×8 block of the image (luma 16 + 8·(n mod 28)), so tests can check which frame was read.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from gst_camera_stream import TimestampedFrame
from recording_files.recording_file_writer import RecordingFileWriter
from recording_files.recording_folder import RecordingFolder
from shared.camera_settings import CameraSettings, load_camera_settings
from stream_aligner import AlignedSnapshot

START_NTP = 1_800_000_000.0

CONFIG = {
    "models": [
        {"name": "Ottica 4K", "bandwidth": "highest", "projection": "perspective", "resolution": [48, 28]},
        {"name": "Insta 360 Pro2", "bandwidth": "", "projection": "equirect", "resolution": [64, 32]},
    ],
    "cameras": [
        {"id": "insta_1", "name": "Insta 1", "model": "Insta 360 Pro2", "protocol": "rtsp", "flip": True,
         "lat_top_deg": 90, "lat_bottom_deg": -90},
        {"id": "insta_2", "name": "Insta 2", "model": "Insta 360 Pro2", "protocol": "rtsp", "flip": True,
         "lat_top_deg": 90, "lat_bottom_deg": -90},
        {"id": "ottica_1", "name": "Ottica 1", "model": "Ottica 4K", "protocol": "ndi", "flip": False},
    ],
}


def settings(config: dict = CONFIG) -> dict[str, CameraSettings]:
    return load_camera_settings(config)


def frame_number_in(image: np.ndarray) -> int:
    """The frame number written by `numbered_image` (mod 28), read back from a BGR image."""
    luma = float(np.mean(image[:8, :8]))
    return int(round((luma - 16) / 8)) % 28


def numbered_image(camera_id: str, number: int, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    rng = np.random.default_rng(abs(hash(camera_id)) % 1000)
    image = rng.integers(60, 200, (height, width, 3), dtype=np.uint8)   # same background every frame
    image[:8, :8] = 16 + 8 * (number % 28)
    return image


@dataclass
class SyntheticRecordingPlan:
    seconds: float = 2.0
    snapshot_rate: float = 30.0
    camera_rates: dict[str, float] = field(default_factory=lambda: {"insta_1": 30.0, "insta_2": 30.0, "ottica_1": 30.0})
    missing: dict[str, list[int]] = field(default_factory=dict)        # camera → snapshot rows without a frame
    residual_ms: dict[str, float] = field(default_factory=dict)        # camera → constant residual (default 2 ms)
    dropped_at_rows: dict[int, int] = field(default_factory=dict)      # row → snapshots dropped just before it
    aligner_off_rows: list[int] = field(default_factory=list)
    image: Callable[[str, int, tuple[int, int]], np.ndarray] = numbered_image


def write_synthetic_recording(folder: Path, plan: SyntheticRecordingPlan = SyntheticRecordingPlan(),
                              camera_settings: dict[str, CameraSettings] | None = None) -> RecordingFolder:
    camera_settings = camera_settings or settings()
    cameras = [camera_settings[c] for c in plan.camera_rates]
    writer = RecordingFileWriter(Path(folder), cameras, time_reference_camera_id=cameras[0].camera_id)
    writer.note_aligner_change("start", True, {c.camera_id: 0.0 for c in cameras}, {})
    frames: dict[str, TimestampedFrame] = {}
    dropped_total = 0
    for row in range(int(round(plan.seconds * plan.snapshot_rate))):
        t = row / plan.snapshot_rate
        snapshot_frames, residuals = {}, {}
        for camera in cameras:
            camera_id = camera.camera_id
            number = int(np.floor(t * plan.camera_rates[camera_id] + 1e-9))
            if camera_id not in frames or frames[camera_id].ntp_timestamp != START_NTP + number / plan.camera_rates[camera_id]:
                frames[camera_id] = TimestampedFrame(frame=plan.image(camera_id, number, camera.resolution),
                                                     ntp_timestamp=START_NTP + number / plan.camera_rates[camera_id],
                                                     capture_monotonic=0.0)
            if row in plan.missing.get(camera_id, []):
                snapshot_frames[camera_id] = None
            else:
                snapshot_frames[camera_id] = frames[camera_id]
                residuals[camera_id] = plan.residual_ms.get(camera_id, 2.0)
        dropped_total += plan.dropped_at_rows.get(row, 0)
        writer.write_snapshot(AlignedSnapshot(reference_ntp=START_NTP + t, frames=snapshot_frames, residuals_ms=residuals),
                              row not in plan.aligner_off_rows, dropped_total)
    writer.note_aligner_change("stop", True, {c.camera_id: 0.0 for c in cameras}, {})
    writer.close(dropped_total=dropped_total)
    return RecordingFolder(Path(folder))
