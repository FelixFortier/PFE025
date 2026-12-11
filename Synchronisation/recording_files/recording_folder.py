"""
recording_folder.py – the read side of a recording (used by blocks 4–5).

Only recordings with recording.json are supported (no legacy recordings, user 2026-12-10).
`find_issues()` returns warnings; it never refuses a recording (validations never block).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from recording_files.recording_manifest import SNAPSHOT_LOG_FILE_NAME, RecordingManifest

CameraId = str


class RawI420Video:
    """Memory-mapped raw I420 file: frame k starts at byte k·w·h·1.5."""

    def __init__(self, path: Path, width: int, height: int):
        self.path = Path(path)
        self.width, self.height = width, height
        self.frame_bytes = width * height * 3 // 2
        size = self.path.stat().st_size
        self.frame_count = size // self.frame_bytes
        self.extra_bytes = size - self.frame_count * self.frame_bytes   # > 0 means a damaged file
        self._data = (np.memmap(self.path, dtype=np.uint8, mode="r") if self.frame_count
                      else np.zeros(0, np.uint8))

    def _frame_bytes_at(self, index: int) -> np.ndarray:
        if not 0 <= index < self.frame_count:
            raise IndexError(f"frame {index} out of range (0..{self.frame_count - 1}) in {self.path.name}")
        start = index * self.frame_bytes
        return self._data[start:start + self.frame_bytes]

    def read_planes(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(Y (h, w), U (h/2, w/2), V (h/2, w/2)) uint8, copies."""
        data = self._frame_bytes_at(index)
        w, h = self.width, self.height
        luma_size, chroma_size = w * h, (w // 2) * (h // 2)
        y = np.array(data[:luma_size]).reshape(h, w)
        u = np.array(data[luma_size:luma_size + chroma_size]).reshape(h // 2, w // 2)
        v = np.array(data[luma_size + chroma_size:]).reshape(h // 2, w // 2)
        return y, u, v

    def read_bgr(self, index: int) -> np.ndarray:
        data = np.array(self._frame_bytes_at(index)).reshape(self.height * 3 // 2, self.width)
        return cv2.cvtColor(data, cv2.COLOR_YUV2BGR_I420)


@dataclass
class CameraLogRow:
    frame_idx: int
    ntp_timestamp: float
    mean_luma: float
    repeated_missing: bool        # no frame from this camera for the snapshot: its last frame was written again
    repeated_same_frame: bool     # the aligner handed over the same frame as the previous row

    @property
    def repeated(self) -> bool:
        """Either reason; block 4 does not run inference on repeated frames."""
        return self.repeated_missing or self.repeated_same_frame


@dataclass
class SnapshotLogRow:
    row: int
    reference_ntp: float
    aligner_enabled: bool
    dropped_before: int
    camera_ntp: dict[CameraId, float]              # cameras whose file was stopped are absent
    residual_ms: dict[CameraId, float]
    repeated_missing: dict[CameraId, bool]
    repeated_same_frame: dict[CameraId, bool]


def recorded_pixel_differences(info, settings) -> dict[str, tuple]:
    """Settings that change the RECORDED pixels (resolution, flip, stereo eye, NDI bandwidth):
    {name: (as recorded, as configured now)} for those that differ. The other settings in the
    fingerprint (lens profile, static mask, clock box, latitude range) act only when frames are
    prepared, so for a raw recording the current ones are simply used."""
    recorded = {"resolution": tuple(info.resolution), "flip": info.flip, "stereo_eye": info.stereo_eye,
                "ndi_bandwidth": info.ndi_bandwidth}
    configured = {"resolution": tuple(settings.resolution) if settings.resolution else tuple(info.resolution),
                  "flip": settings.flip, "stereo_eye": settings.stereo_eye, "ndi_bandwidth": settings.ndi_bandwidth}
    return {name: (recorded[name], configured[name]) for name in recorded if recorded[name] != configured[name]}


# OLD-RECORDING COMPAT (record_20261210_172123): remove after the lab check (docs/test_plan_phase3_4.md §5).
# That recording was made before the Instas got flip: true, so its frames are upside down.
def frame_as_configured(frame: np.ndarray, recorded_flip: bool, configured_flip: bool) -> np.ndarray:
    """A recorded frame turned the way the current config stores frames (180° when the flips differ)."""
    return np.ascontiguousarray(frame[::-1, ::-1]) if recorded_flip != configured_flip else frame


@dataclass
class RecordingIssue:
    camera_id: CameraId | None
    message: str
    excludes_camera: bool          # True: the camera can't be used as is (block 4 proposes to leave it out)


class RecordingFolder:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.manifest = RecordingManifest.load(self.path)     # FileNotFoundError: not a recording (or a legacy one)

    def camera_ids(self) -> list[CameraId]:
        return list(self.manifest.cameras)

    def open_video(self, camera_id: CameraId) -> RawI420Video:
        info = self.manifest.cameras[camera_id]
        width, height = info.resolution
        return RawI420Video(self.path / info.video_file, width, height)

    def read_bgr_as_configured(self, camera_id: CameraId, index: int, settings) -> np.ndarray:
        """Frame `index` turned the way the current settings store frames (blocks 4–5 read frames here)."""
        frame = self.open_video(camera_id).read_bgr(index)
        return frame_as_configured(frame, self.manifest.cameras[camera_id].flip, settings.flip)

    def read_camera_log(self, camera_id: CameraId) -> list[CameraLogRow]:
        info = self.manifest.cameras[camera_id]
        with open(self.path / info.log_file, encoding="utf-8", newline="") as handle:
            return [CameraLogRow(int(r["frame_idx"]), float(r["ntp_timestamp"]), float(r["mean_luma"]),
                                 r["repeated_missing"] == "1", r["repeated_same_frame"] == "1")
                    for r in csv.DictReader(handle)]

    def read_snapshot_log(self) -> list[SnapshotLogRow]:
        rows = []
        with open(self.path / SNAPSHOT_LOG_FILE_NAME, encoding="utf-8", newline="") as handle:
            for r in csv.DictReader(handle):
                row = SnapshotLogRow(int(r["row"]), float(r["reference_ntp"]), r["aligner_enabled"] == "1",
                                     int(r["dropped_before"]), {}, {}, {}, {})
                for camera_id in self.manifest.cameras:
                    ntp = r.get(f"{camera_id}_ntp", "")
                    if ntp == "":
                        continue                                   # file stopped for this camera
                    row.camera_ntp[camera_id] = float(ntp)
                    residual = r.get(f"{camera_id}_residual_ms", "")
                    if residual != "":
                        row.residual_ms[camera_id] = float(residual)
                    row.repeated_missing[camera_id] = r[f"{camera_id}_repeated_missing"] == "1"
                    row.repeated_same_frame[camera_id] = r[f"{camera_id}_repeated_same_frame"] == "1"
                rows.append(row)
        return rows

    def find_issues(self, settings: dict) -> list[RecordingIssue]:
        """Warnings about this recording, compared with the current camera settings (dict camera_id → CameraSettings)."""
        issues: list[RecordingIssue] = []
        manifest = self.manifest
        if manifest.snapshot_count == 0:
            issues.append(RecordingIssue(None, "no snapshot was written (some camera never delivered a frame?)", True))
            return issues

        for camera_id, info in manifest.cameras.items():
            video_path = self.path / info.video_file
            if not video_path.is_file():
                issues.append(RecordingIssue(camera_id, f"{info.video_file} is missing", True))
                continue
            video = RawI420Video(video_path, *info.resolution)
            if video.extra_bytes or video.frame_count != info.frame_count:
                issues.append(RecordingIssue(
                    camera_id, f"{info.video_file}: size gives {video.frame_count} frames"
                    f"{f' + {video.extra_bytes} extra bytes' if video.extra_bytes else ''}, "
                    f"manifest says {info.frame_count}", True))
            if info.frame_count != manifest.snapshot_count:
                issues.append(RecordingIssue(
                    camera_id, f"{info.frame_count} frames for {manifest.snapshot_count} snapshots "
                    "(its file was stopped)", True))
            for flag in info.flagged:
                issues.append(RecordingIssue(camera_id, flag, False))

            current = settings.get(camera_id)
            if current is None:
                issues.append(RecordingIssue(camera_id, "camera not in the current config", False))
                continue
            differences = recorded_pixel_differences(info, current)
            pixels_differ = bool(differences)
            if "flip" in differences:
                recorded, configured = differences.pop("flip")
                issues.append(RecordingIssue(
                    camera_id, f"recorded with flip {recorded}, the config now says {configured}: its frames are "
                    "turned 180° when read (old recording)", False))
            if differences:
                issues.append(RecordingIssue(
                    camera_id, "camera settings changed since the recording: " + ", ".join(
                        f"{name} recorded {recorded}, now {configured}" for name, (recorded, configured)
                        in differences.items()) + ": results may be wrong", False))
            if not pixels_differ and current.preparation_fingerprint() != info.preparation_fingerprint:
                issues.append(RecordingIssue(
                    camera_id, "preparation settings changed since the recording (lens profile, masks, clock box, "
                    "latitude range): the current ones are used (fine: the recording holds raw frames)", False))

        rows = self.read_snapshot_log()
        aligner_off = sum(1 for row in rows if not row.aligner_enabled)
        if aligner_off:
            issues.append(RecordingIssue(None, f"{aligner_off} of {len(rows)} snapshots were recorded "
                                               "with stream alignment OFF", False))
        if manifest.dropped_total:
            issues.append(RecordingIssue(None, f"{manifest.dropped_total} snapshots dropped while recording "
                                               "(recording queue full)", False))
        for camera_id in manifest.cameras:
            missing = sum(1 for row in rows if row.repeated_missing.get(camera_id))
            if missing:
                issues.append(RecordingIssue(camera_id, f"{missing} of {len(rows)} frames repeated because "
                                                        "the camera had no frame (stream lag or dropout)", False))
        return issues
