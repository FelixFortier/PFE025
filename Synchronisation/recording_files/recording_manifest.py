"""
recording_manifest.py – recording.json (spec R5), written by RecordingFileWriter at stop.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

CameraId = str
MANIFEST_FILE_NAME = "recording.json"
SNAPSHOT_LOG_FILE_NAME = "snapshots.csv"


@dataclass
class RecordedCameraInfo:
    camera_id: CameraId
    name: str
    model: str
    projection: str
    resolution: tuple[int, int]            # (W, H) actually written
    flip: bool
    stereo_eye: str | None
    ndi_bandwidth: str | None
    preparation_fingerprint: str
    video_file: str                        # <camera_id>.yuv, raw I420
    log_file: str                          # <camera_id>.csv
    frame_count: int                       # frames in video_file (= snapshot_count unless the file was stopped)
    flagged: list[str] = field(default_factory=list)   # frame-size change, timestamp going back, resolution ≠ config…


@dataclass
class RecordingManifest:
    format_version: int
    start_time: str                        # ISO local time of the first written snapshot
    stop_time: str
    snapshot_count: int
    dropped_total: int                     # snapshots dropped before writing (recording queue full)
    time_reference_camera_id: CameraId | None   # the aligner's time reference; None if alignment was never on. NOT the rig's space reference
    aligner_offsets: list[dict]            # {time, reason, aligner_enabled, offsets_s, delays_ms} at start, each change, and stop
    cameras: dict[CameraId, RecordedCameraInfo]

    def save(self, folder: Path) -> Path:
        path = Path(folder) / MANIFEST_FILE_NAME
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, folder: Path) -> "RecordingManifest":
        data = json.loads((Path(folder) / MANIFEST_FILE_NAME).read_text(encoding="utf-8"))
        cameras = {}
        for camera_id, info in data["cameras"].items():
            info["resolution"] = tuple(info["resolution"])
            cameras[camera_id] = RecordedCameraInfo(**info)
        data["cameras"] = cameras
        return cls(**data)
