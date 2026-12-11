"""
capture_step.py – block 1: one still per camera into a pose calibration session.

    check_streams(ids)  → warnings (never blocks): no frame / frame older than 1 s / black /
                          size differs from config "resolution"
    capture(ids, countdown_s, progress) → warnings
        countdown (so the operator can leave the 360 cameras' view) → two frames per camera
        FRAME_GAP_S apart → if they differ beyond noise, something moved: warn (the window offers
        a retake) → keep the SECOND frame → frames/<camera_id>.png + session.json

The frames are the ones the app stores (already flipped). The Ottica clock box and the
static mask are left out of the motion check (the clock changes every second).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import cv2
import numpy as np

from pose_calibration.session_folder import PoseCalibrationSessionFolder
from shared.camera_settings import CameraSettings
from shared.image_preparation import load_static_mask
from shared.progress import ProgressReporter

DEFAULT_COUNTDOWN_S = 10.0
FRAME_GAP_S = 1.0
MAX_FRAME_AGE_S = 1.0
BLACK_MEAN_LEVEL = 8.0               # mean grey level below this = a black frame
MOTION_ANALYSIS_WIDTH = 320          # frames are compared at this width (averages away compression noise)
MOTION_PIXEL_THRESHOLD = 25          # grey-level difference that counts as "changed" at that width
MOTION_FRACTION_WARNING = 0.005      # warn above 0.5 % changed pixels

CAPTURE_CHECKLIST = (
    "The room is static: furniture is fine, people out of every camera's view.",
    "The lighting is the one of the recording.",
    "Insta360: stabilisation / horizon levelling OFF.",
    "Exposure, focus and zoom are locked (and stay as they are for the recording).",
    "Optional: 8–12 tape crosses or printed markers on the walls and the floor (good points to pick later).",
)


class CaptureCancelled(RuntimeError):
    pass


@dataclass
class CameraFrame:
    image_bgr: np.ndarray
    ntp_timestamp: float
    capture_monotonic: float
    sequence_number: int


def latest_camera_frame(stream) -> CameraFrame | None:
    """The newest frame of a live stream (RtpCameraStream / NdiCameraStream), copied."""
    frame = stream.latest_frame() if hasattr(stream, "latest_frame") else (stream.get_buffer_snapshot() or [None])[-1]
    if frame is None:
        return None
    return CameraFrame(np.array(frame.frame, copy=True), float(frame.ntp_timestamp),
                       float(frame.capture_monotonic), int(getattr(frame, "sequence_number", 0)))


def frame_problems(frame: CameraFrame | None, settings: CameraSettings, now_monotonic: float) -> list[str]:
    """The automatic checks of block 1 step 2, as warning texts."""
    if frame is None:
        return [f"{settings.camera_id}: no frame yet"]
    problems = []
    age = now_monotonic - frame.capture_monotonic
    if age > MAX_FRAME_AGE_S:
        problems.append(f"{settings.camera_id}: the newest frame is {age:.1f} s old (stream stalled?)")
    height, width = frame.image_bgr.shape[:2]
    if settings.resolution and tuple(settings.resolution) != (width, height):
        problems.append(f"{settings.camera_id}: frame is {width}x{height}, config resolution is "
                        f"{settings.resolution[0]}x{settings.resolution[1]}")
    if float(frame.image_bgr.mean()) < BLACK_MEAN_LEVEL:
        problems.append(f"{settings.camera_id}: the frame is black (lens cap? exposure?)")
    return problems


def motion_fraction(first_bgr: np.ndarray, second_bgr: np.ndarray, ignore_mask: np.ndarray | None = None) -> float:
    """Share of (downscaled) pixels whose grey level changed by more than MOTION_PIXEL_THRESHOLD.
    ignore_mask: (H, W) bool at frame size, True = leave out (clock box, static mask)."""
    if first_bgr.shape != second_bgr.shape:
        return 1.0
    height, width = first_bgr.shape[:2]
    size = (MOTION_ANALYSIS_WIDTH, max(1, round(height * MOTION_ANALYSIS_WIDTH / width)))
    grey = [cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA).astype(np.int16)
            for image in (first_bgr, second_bgr)]
    changed = np.abs(grey[0] - grey[1]) > MOTION_PIXEL_THRESHOLD
    if ignore_mask is not None:
        keep = cv2.resize(ignore_mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) == 0
        return float(changed[keep].mean()) if keep.any() else 0.0
    return float(changed.mean())


def motion_ignore_mask(settings: CameraSettings, frame_shape: tuple[int, ...]) -> np.ndarray | None:
    height, width = frame_shape[:2]
    ignore = np.zeros((height, width), bool)
    if settings.timestamp_box is not None:
        x, y, w, h = settings.timestamp_box
        ignore[max(0, y):y + h, max(0, x):x + w] = True
    static = load_static_mask(settings)
    if static is not None and static.shape == (height, width):
        ignore |= ~static
    return ignore if ignore.any() else None


class CameraCaptureStep:
    def __init__(self, streams: dict, settings: dict[str, CameraSettings], session: PoseCalibrationSessionFolder,
                 frame_gap_s: float = FRAME_GAP_S):
        self.streams = streams
        self.settings = settings
        self.session = session
        self.frame_gap_s = frame_gap_s
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def check_streams(self, camera_ids: list[str]) -> list[str]:
        warnings = []
        for camera_id in camera_ids:
            if camera_id not in self.streams:
                warnings.append(f"{camera_id}: no live stream")
                continue
            warnings += frame_problems(latest_camera_frame(self.streams[camera_id]), self.settings[camera_id],
                                       time.monotonic())
        return warnings

    def capture(self, camera_ids: list[str], countdown_s: float, progress: ProgressReporter) -> list[str]:
        """Countdown, then two frames per camera FRAME_GAP_S apart; saves the second one.
        Returns warnings (motion, stalled or black stream…); raises CaptureCancelled."""
        self._cancel.clear()
        camera_ids = [camera_id for camera_id in camera_ids if camera_id in self.streams]
        if not camera_ids:
            raise ValueError("no camera with a live stream was chosen")
        remaining = float(countdown_s)
        while remaining > 0:
            progress(0, f"Picture in {int(np.ceil(remaining))} s… leave the cameras' view")
            step = min(1.0, remaining)
            self._wait(step)
            remaining -= step
        progress(5, "Taking the first frames…")
        first = {camera_id: latest_camera_frame(self.streams[camera_id]) for camera_id in camera_ids}
        self._wait(self.frame_gap_s)
        progress(10, "Taking the second frames…")
        now = time.monotonic()
        second = {camera_id: latest_camera_frame(self.streams[camera_id]) for camera_id in camera_ids}

        warnings, captures = [], {}
        self.session.frames_folder().mkdir(parents=True, exist_ok=True)
        for index, camera_id in enumerate(camera_ids):
            settings = self.settings[camera_id]
            frame, earlier = second[camera_id], first[camera_id]
            camera_warnings = frame_problems(frame, settings, now)
            if frame is None:
                warnings += camera_warnings + [f"{camera_id}: not captured"]
                continue
            moved = None
            if earlier is not None and earlier.sequence_number == frame.sequence_number \
                    and earlier.capture_monotonic == frame.capture_monotonic:
                camera_warnings.append(f"{camera_id}: no new frame in {self.frame_gap_s:.0f} s (stream frozen?)")
            elif earlier is not None:
                moved = motion_fraction(earlier.image_bgr, frame.image_bgr,
                                        motion_ignore_mask(settings, frame.image_bgr.shape))
                if moved > MOTION_FRACTION_WARNING:
                    camera_warnings.append(f"{camera_id}: {moved:.1%} of the image changed in {self.frame_gap_s:.0f} s: "
                                           f"something moved, retake this camera")
            progress(10 + int(85 * (index + 1) / len(camera_ids)), f"Saving {camera_id}…")
            ok, encoded = cv2.imencode(".png", frame.image_bgr)
            if not ok:
                warnings.append(f"{camera_id}: could not encode the frame")
                continue
            encoded.tofile(str(self.session.frame_path(camera_id)))
            height, width = frame.image_bgr.shape[:2]
            captures[camera_id] = {
                "name": settings.name, "model": settings.model, "projection": settings.projection,
                "flip": settings.flip, "stereo_eye": settings.stereo_eye,
                "lat_top_deg": settings.lat_top_deg, "lat_bottom_deg": settings.lat_bottom_deg,
                "lens_profile": str(settings.lens_profile_path) if settings.lens_profile_path else None,
                "static_mask": str(settings.static_mask_path) if settings.static_mask_path else None,
                "timestamp_box": list(settings.timestamp_box) if settings.timestamp_box else None,
                "resolution": [width, height], "frame_ntp_timestamp": frame.ntp_timestamp,
                "captured_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "preparation_fingerprint": settings.preparation_fingerprint(),
                "motion_fraction": moved, "warnings": camera_warnings,
            }
            warnings += camera_warnings
        if captures:
            self.session.write_camera_captures(captures)
        progress(100, f"Captured {len(captures)} camera(s)" + (f", {len(warnings)} warning(s)" if warnings else ""))
        return warnings

    def _wait(self, seconds: float) -> None:
        if seconds > 0 and self._cancel.wait(seconds):
            raise CaptureCancelled("capture cancelled")
        if self._cancel.is_set():
            raise CaptureCancelled("capture cancelled")
