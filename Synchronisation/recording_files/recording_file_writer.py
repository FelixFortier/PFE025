"""
recording_file_writer.py – writes one recording folder (spec R1–R8).

Files, all named by camera_id (never by display name):
  <camera_id>.yuv   raw I420 frames, one per written snapshot
  <camera_id>.csv   frame_idx, ntp_timestamp, mean_luma, repeated_missing, repeated_same_frame
  snapshots.csv     row, reference_ntp, aligner_enabled, dropped_before,
                    then per camera: <id>_ntp, <id>_residual_ms, <id>_repeated_missing, <id>_repeated_same_frame
  recording.json    written by close() (RecordingManifest)

Rules:
  R1  nothing is written until every camera has delivered a frame;
  R2  so row k is snapshot k for every camera:
        - camera missing from the snapshot -> its last frame again, repeated_missing = 1;
        - same frame as the previous row (same ntp_timestamp) -> written, repeated_same_frame = 1;
  R6  odd width/height -> RecordingRefusedError (nothing written);
      a frame-size change -> that camera's file stops, and it is flagged;
      a timestamp going backwards -> flagged (the row is kept);
  R8  no T01.json.

Threads: write_snapshot() and close() are called by the recording thread only.
note_aligner_change() may come from the GUI thread; it only appends under a lock.
"""
from __future__ import annotations

import datetime
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from recording_files.recording_manifest import (SNAPSHOT_LOG_FILE_NAME, RecordedCameraInfo,
                                                RecordingManifest)
from shared.camera_settings import CameraSettings

CameraId = str


class RecordingRefusedError(RuntimeError):
    """The recording cannot start (e.g. odd frame size). Nothing has been written."""


@dataclass
class _CameraTrack:
    """Writing state of one camera."""
    settings: CameraSettings
    fingerprint: str
    size: tuple[int, int] = (0, 0)               # (W, H) of the first frame
    video_file: object = None
    log_file: object = None
    frame_count: int = 0
    stopped: bool = False                        # file stopped after a frame-size change
    last_i420: np.ndarray | None = None
    last_ntp: float = 0.0
    last_mean_luma: float = 0.0
    flagged: list[str] = field(default_factory=list)
    timestamp_back_count: int = 0
    timestamp_back_first: str = ""


class RecordingFileWriter:
    FORMAT_VERSION = 2

    def __init__(self, folder: Path, cameras: list[CameraSettings],
                 time_reference_camera_id: CameraId | None):
        """`time_reference_camera_id` = the aligner's reference (its first camera)."""
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._tracks = {settings.camera_id: _CameraTrack(settings, settings.preparation_fingerprint())
                        for settings in cameras}
        self._time_reference_camera_id = time_reference_camera_id
        self._started = False
        self.waiting_for: list[CameraId] = list(self._tracks)   # cameras without a frame yet (R1)
        self._snapshot_log = None
        self._snapshot_count = 0
        self._dropped_at_start = 0
        self._last_dropped_total = 0
        self._aligner_was_enabled = False
        self._start_time = ""
        self._aligner_changes: list[dict] = []
        self._aligner_lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=max(1, len(cameras)), thread_name_prefix="RecConvert")

    # ── public ───────────────────────────────────────────────────────────────

    @property
    def snapshot_count(self) -> int:
        return self._snapshot_count

    @property
    def started(self) -> bool:
        return self._started

    def note_aligner_change(self, reason: str, aligner_enabled: bool,
                            offsets_s: dict, delays_ms: dict) -> None:
        """Record the aligner offsets and per-camera delays (start, recalibration, flash calib, stop)."""
        entry = {
            "time": datetime.datetime.now().isoformat(timespec="milliseconds"),
            "reason": reason,
            "aligner_enabled": bool(aligner_enabled),
            "offsets_s": {k: float(v) for k, v in offsets_s.items()},
            "delays_ms": delays_ms,
        }
        with self._aligner_lock:
            self._aligner_changes.append(entry)

    def write_snapshot(self, snapshot, aligner_enabled: bool, dropped_total: int) -> bool:
        """Write one AlignedSnapshot as one row for every camera.

        Returns False (and writes nothing) while some camera has not delivered a frame yet (R1).
        `dropped_total` = snapshots dropped so far by the recording queue.
        """
        if not self._started:
            if not self._all_cameras_have_a_frame(snapshot):
                return False
            self._start(snapshot, dropped_total)

        row = self._snapshot_count
        dropped_before = dropped_total - self._last_dropped_total
        self._last_dropped_total = dropped_total
        if aligner_enabled:
            self._aligner_was_enabled = True

        frames = {camera_id: snapshot.frames.get(camera_id) for camera_id in self._tracks}
        futures = {camera_id: self._pool.submit(self._write_camera_frame, self._tracks[camera_id], frames[camera_id], row)
                   for camera_id in self._tracks}
        cells = [str(row), f"{snapshot.reference_ntp:.6f}", str(int(bool(aligner_enabled))), str(dropped_before)]
        for camera_id, future in futures.items():
            written = future.result()          # raises any error from the conversion thread
            residual = snapshot.residuals_ms.get(camera_id)
            if written is None:                # camera file stopped
                cells += ["", "", "", ""]
            else:
                ntp, missing, same_frame = written
                cells += [f"{ntp:.6f}", "" if residual is None else f"{residual:.3f}",
                          str(int(missing)), str(int(same_frame))]
        self._snapshot_log.write(",".join(cells) + "\n")
        self._snapshot_count += 1
        return True

    def close(self, dropped_total: int | None = None) -> RecordingManifest:
        """Close every file and write recording.json. Safe to call once, even if nothing was written."""
        if dropped_total is not None and self._started:
            self._last_dropped_total = dropped_total
        self._pool.shutdown(wait=True)
        for track in self._tracks.values():
            for handle in (track.video_file, track.log_file):
                if handle is not None:
                    handle.close()
            track.video_file = track.log_file = None
            if track.timestamp_back_count:
                track.flagged.append(f"timestamp went backwards {track.timestamp_back_count} time(s), "
                                     f"first {track.timestamp_back_first}")
        if self._snapshot_log is not None:
            self._snapshot_log.close()
            self._snapshot_log = None

        with self._aligner_lock:
            aligner_changes = list(self._aligner_changes)
        manifest = RecordingManifest(
            format_version=self.FORMAT_VERSION,
            start_time=self._start_time,
            stop_time=datetime.datetime.now().isoformat(timespec="seconds"),
            snapshot_count=self._snapshot_count,
            dropped_total=(self._last_dropped_total - self._dropped_at_start) if self._started else 0,
            time_reference_camera_id=self._time_reference_camera_id if self._aligner_was_enabled else None,
            aligner_offsets=aligner_changes,
            cameras={camera_id: self._camera_info(track) for camera_id, track in self._tracks.items()},
        )
        manifest.save(self.folder)
        return manifest

    # ── internals ────────────────────────────────────────────────────────────

    def _all_cameras_have_a_frame(self, snapshot) -> bool:
        self.waiting_for = [camera_id for camera_id in self._tracks
                            if snapshot.frames.get(camera_id) is None or snapshot.frames[camera_id].frame is None]
        return not self.waiting_for

    def _start(self, snapshot, dropped_total: int) -> None:
        """First complete snapshot: check sizes, open every file (R1, R3, R6)."""
        odd = []
        for camera_id, track in self._tracks.items():
            height, width = snapshot.frames[camera_id].frame.shape[:2]
            track.size = (width, height)
            if width % 2 or height % 2:
                odd.append(f"{camera_id} {width}x{height}")
        if odd:
            raise RecordingRefusedError("odd frame size (I420 and TMIV need even sizes): " + ", ".join(odd))

        for camera_id, track in self._tracks.items():
            expected = track.settings.resolution
            if expected is not None and tuple(expected) != track.size:
                track.flagged.append(f"stream is {track.size[0]}x{track.size[1]}, "
                                     f"config expects {expected[0]}x{expected[1]}")
            track.video_file = open(self.folder / f"{camera_id}.yuv", "wb")
            track.log_file = open(self.folder / f"{camera_id}.csv", "w", encoding="utf-8", newline="")
            track.log_file.write("frame_idx,ntp_timestamp,mean_luma,repeated_missing,repeated_same_frame\n")

        header = ["row", "reference_ntp", "aligner_enabled", "dropped_before"]
        for camera_id in self._tracks:
            header += [f"{camera_id}_ntp", f"{camera_id}_residual_ms",
                       f"{camera_id}_repeated_missing", f"{camera_id}_repeated_same_frame"]
        self._snapshot_log = open(self.folder / SNAPSHOT_LOG_FILE_NAME, "w", encoding="utf-8", newline="")
        self._snapshot_log.write(",".join(header) + "\n")

        self._dropped_at_start = dropped_total
        self._last_dropped_total = dropped_total
        self._start_time = datetime.datetime.now().isoformat(timespec="seconds")
        self._started = True

    @staticmethod
    def _write_camera_frame(track: _CameraTrack, timestamped_frame, row: int):
        """Write one frame for one camera. Returns (ntp, repeated_missing, repeated_same_frame), or None if stopped."""
        if track.stopped:
            return None
        image = None if timestamped_frame is None else timestamped_frame.frame
        missing = image is None
        same_frame = False

        if missing:
            i420, ntp, mean_luma = track.last_i420, track.last_ntp, track.last_mean_luma
        else:
            height, width = image.shape[:2]
            if (width, height) != track.size:
                track.stopped = True
                track.flagged.append(f"frame size changed from {track.size[0]}x{track.size[1]} to {width}x{height} "
                                     f"at row {row}: file stopped after {track.frame_count} frames")
                track.video_file.close()
                track.log_file.close()
                track.video_file = track.log_file = None
                return None
            ntp = float(timestamped_frame.ntp_timestamp)
            if track.frame_count and ntp == track.last_ntp:
                same_frame = True
                i420, mean_luma = track.last_i420, track.last_mean_luma
            else:
                if track.frame_count and ntp < track.last_ntp:
                    track.timestamp_back_count += 1
                    if track.timestamp_back_count == 1:
                        track.timestamp_back_first = f"at row {row} by {track.last_ntp - ntp:.3f} s"
                i420 = cv2.cvtColor(image, cv2.COLOR_BGR2YUV_I420)
                # Y plane only. cv2.mean gives the same value as numpy's mean, ~20x faster (0.2 vs 4.4 ms on 4K).
                mean_luma = float(cv2.mean(i420[:height])[0])

        track.video_file.write(i420.data)
        track.log_file.write(f"{track.frame_count},{ntp:.6f},{mean_luma:.2f},{int(missing)},{int(same_frame)}\n")
        track.frame_count += 1
        track.last_i420, track.last_ntp, track.last_mean_luma = i420, ntp, mean_luma
        return ntp, missing, same_frame

    def _camera_info(self, track: _CameraTrack) -> RecordedCameraInfo:
        settings = track.settings
        return RecordedCameraInfo(
            camera_id=settings.camera_id, name=settings.name, model=settings.model,
            projection=settings.projection, resolution=track.size, flip=settings.flip,
            stereo_eye=settings.stereo_eye, ndi_bandwidth=settings.ndi_bandwidth,
            preparation_fingerprint=track.fingerprint,
            video_file=f"{settings.camera_id}.yuv", log_file=f"{settings.camera_id}.csv",
            frame_count=track.frame_count, flagged=list(track.flagged),
        )
