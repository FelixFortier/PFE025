"""depth_job.py – 4.1: which recording, rig, clip and cameras; the checks; the disk/time estimate.

Every check returns warnings (RecordingIssue); nothing blocks (rule: validations never block).
A camera that can't be used as is has `excludes_camera=True`: it is proposed for exclusion.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from depth.recording_timeline import DepthJobSettings, RecordingTimeline
from recording_files.recording_folder import RecordingFolder, RecordingIssue
from shared.camera_rig import CameraRig, RigCameraChoices
from shared.camera_settings import CameraSettings

CameraId = str
DEFAULT_CLIP_SECONDS = 30.0
# Inference seconds per frame (E0, lab PC) and the one-off start of each model call (weights load;
# phase 1 step 4 live runs: DAP 3 stills 20 s, VDA 64 frames 22 s).
SECONDS_PER_FRAME = {"dap": 0.12, "video_depth_anything": 0.155}
MODEL_START_SECONDS = {"dap": 15.0, "video_depth_anything": 11.0}
DAP_GRID = (1024, 512)                      # (W, H): DAP's output is always this grid


def model_for(projection: str) -> str:
    """Depth model per projection (section B): DAP for panoramas, Video Depth Anything for perspective."""
    return "dap" if projection.startswith("equirect") else "video_depth_anything"


def default_job(recording: RecordingFolder, rig: CameraRig, rig_path: Path,
                clip_seconds: float = DEFAULT_CLIP_SECONDS) -> DepthJobSettings:
    """The first `clip_seconds` of the recording; the cameras in both the rig and the recording that
    rig_camera_choices.json does not exclude (no file = all)."""
    rows = recording.read_snapshot_log()
    duration = rows[-1].reference_ntp - rows[0].reference_ntp if rows else 0.0
    choices = RigCameraChoices.load(rig_path)
    rig_ids = {c.camera_id for c in rig.cameras}
    cameras = [c for c in recording.camera_ids() if c in rig_ids and choices.is_included(c)]
    return DepthJobSettings(0.0, min(duration, clip_seconds), cameras)


def check_recording_against_rig(recording: RecordingFolder, rig: CameraRig) -> list[RecordingIssue]:
    """Same cameras, same resolution as at the calibration."""
    issues = []
    rig_ids = [c.camera_id for c in rig.cameras]
    for camera_id in recording.camera_ids():
        if camera_id not in rig_ids:
            issues.append(RecordingIssue(camera_id, "recorded but not in the rig (not calibrated): excluded", True))
    for entry in rig.cameras:
        if entry.camera_id not in recording.manifest.cameras:
            issues.append(RecordingIssue(entry.camera_id, "in the rig but not in this recording", False))
            continue
        recorded = tuple(recording.manifest.cameras[entry.camera_id].resolution)
        if recorded != tuple(entry.source_resolution):
            issues.append(RecordingIssue(entry.camera_id, f"recorded at {recorded[0]}x{recorded[1]}, calibrated at "
                                         f"{entry.source_resolution[0]}x{entry.source_resolution[1]}: results are "
                                         "probably wrong", False))
    return issues


def check_settings_against_rig(settings: dict[CameraId, CameraSettings], rig: CameraRig) -> list[RecordingIssue]:
    """The frames are prepared with the CURRENT settings; the rig's depth reference was made with the
    settings of the calibration. Different preparation → the depth is compared with another image."""
    issues = []
    for entry in rig.cameras:
        current = settings.get(entry.camera_id)
        if current is None:
            issues.append(RecordingIssue(entry.camera_id, "in the rig but not in the current config", True))
        elif entry.preparation_fingerprint and current.preparation_fingerprint() != entry.preparation_fingerprint:
            issues.append(RecordingIssue(entry.camera_id, "camera settings changed since the calibration (flip, lens "
                                         "profile, masks…): the depth fit may be wrong; calibrate again or restore "
                                         "the settings", False))
    return issues


@dataclass
class DiskAndTimeEstimate:
    disk_bytes: int
    seconds: float
    per_camera: dict[CameraId, tuple[int, float]]       # camera → (bytes, seconds)


def estimate_disk_and_time(recording: RecordingFolder, rig: CameraRig, job: DepthJobSettings,
                           seconds_per_frame: dict[str, float] = SECONDS_PER_FRAME,
                           timeline: RecordingTimeline | None = None) -> DiskAndTimeEstimate:
    """Raw depth (float16, frames inferred) + final depth (float16) + valid (bool) per tick, at the
    model grid; inference time + one model start per camera (PNG writing not counted)."""
    timeline = timeline or RecordingTimeline.build_from(recording.read_snapshot_log(), job)
    per_camera = {}
    for camera_id in job.camera_ids:
        model = model_for(rig.entry(camera_id).projection)
        width, height = DAP_GRID if model == "dap" else recording.manifest.cameras[camera_id].resolution
        inferred = int((~timeline.is_repeat[camera_id]).sum())
        disk = width * height * (2 * inferred + 3 * timeline.tick_count)
        per_camera[camera_id] = (disk, inferred * seconds_per_frame[model] + MODEL_START_SECONDS[model])
    return DiskAndTimeEstimate(sum(d for d, _ in per_camera.values()), sum(s for _, s in per_camera.values()),
                               per_camera)
