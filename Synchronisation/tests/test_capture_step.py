"""Phase 2.1: PoseCalibrationSessionFolder and CameraCaptureStep, with fake live streams."""
import json
import threading
import time

import numpy as np
import pytest

from gst_camera_stream import TimestampedFrame
from pose_calibration.capture_step import CameraCaptureStep, CaptureCancelled, motion_fraction
from pose_calibration.session_folder import PoseCalibrationSessionFolder
from shared.camera_settings import CameraSettings
from shared.image_preparation import read_colour_image


def _settings(camera_id, projection="perspective", resolution=(320, 180), timestamp_box=None):
    return CameraSettings(camera_id, camera_id.title(), "Model", "ndi", projection, resolution, False, None,
                          90.0 if projection != "perspective" else None, -90.0 if projection != "perspective" else None,
                          None, None, None, timestamp_box)


def _scene(width=320, height=180, seed=0):
    rng = np.random.default_rng(seed)
    image = cv2_blur(rng.integers(40, 220, (height, width, 3), dtype=np.uint8))
    return image


def cv2_blur(image):
    import cv2
    return cv2.GaussianBlur(image, (0, 0), 3)


class FakeStream:
    """Each latest_frame() call returns `frames[i]` with a fresh timestamp (or the same frame when frozen)."""

    def __init__(self, camera_id, frames, frozen=False):
        self.camera_id, self.name = camera_id, camera_id
        self.frames, self.frozen, self.calls = frames, frozen, 0
        self._frozen_frame = None

    def latest_frame(self):
        if self.frozen and self._frozen_frame is not None:
            return self._frozen_frame
        image = self.frames[min(self.calls, len(self.frames) - 1)]
        self.calls += 1
        frame = TimestampedFrame(image, time.time(), time.monotonic(), self.calls)
        self._frozen_frame = frame
        return frame

    def get_buffer_snapshot(self):
        return [self.latest_frame()]


class Progress:
    def __init__(self):
        self.messages = []

    def __call__(self, pct, msg):
        self.messages.append((pct, msg))

    def log(self, line):
        self.messages.append((None, line))


def test_session_folder_paths_steps_and_archive(tmp_path):
    session = PoseCalibrationSessionFolder.create(tmp_path)
    other = PoseCalibrationSessionFolder.create(tmp_path)
    assert session.path != other.path and session.path.parent == tmp_path
    assert PoseCalibrationSessionFolder.open(session.path).session_id == session.session_id
    assert session.completed_steps() == []
    session.write_camera_captures({"a": {"resolution": [4, 2]}})
    session.estimation_folder().mkdir()
    session.estimation_report_path().write_text("{}")
    session.alignment_folder().mkdir()
    session.rig_path().write_text("{}")
    assert session.completed_steps() == ["capture", "estimate", "alignment"]
    session.archive_outputs_after("capture")
    assert session.completed_steps() == ["capture"]
    archived = list((session.path / "_discarded").glob("*/estimate/estimate.json"))
    assert len(archived) == 1 and list((session.path / "_discarded").glob("*/alignment/rig.json"))
    with pytest.raises(FileNotFoundError):
        PoseCalibrationSessionFolder.open(tmp_path / "nope")


def test_capture_saves_the_second_frame_and_session_json(tmp_path):
    session = PoseCalibrationSessionFolder.create(tmp_path)
    still, moved = _scene(seed=1), _scene(seed=1).copy()
    moved[40:140, 100:220] = 20                                          # someone walked through
    streams = {"cam_a": FakeStream("cam_a", [still, still]), "cam_b": FakeStream("cam_b", [still, moved])}
    settings = {"cam_a": _settings("cam_a"), "cam_b": _settings("cam_b")}
    step = CameraCaptureStep(streams, settings, session, frame_gap_s=0.05)
    assert step.check_streams(["cam_a", "cam_b", "cam_x"]) == ["cam_x: no live stream"]
    for stream in streams.values():
        stream.calls = 0                                                  # the check read a frame
    progress = Progress()
    warnings = step.capture(["cam_a", "cam_b"], countdown_s=0.2, progress=progress)
    assert len(warnings) == 1 and "cam_b" in warnings[0] and "moved" in warnings[0]
    assert progress.messages[0] == (0, "Picture in 1 s… leave the cameras' view")
    assert progress.messages[-1][0] == 100
    assert np.array_equal(read_colour_image(session.frame_path("cam_b")), moved)          # the SECOND frame
    data = json.loads(session.session_json_path().read_text(encoding="utf-8"))
    assert set(data["cameras"]) == {"cam_a", "cam_b"}
    assert data["cameras"]["cam_a"]["resolution"] == [320, 180]
    assert data["cameras"]["cam_a"]["motion_fraction"] == 0.0
    assert data["cameras"]["cam_a"]["preparation_fingerprint"] == settings["cam_a"].preparation_fingerprint()
    assert session.captured_camera_ids() == ["cam_a", "cam_b"] and session.completed_steps() == ["capture"]

    # retake only cam_b: cam_a's entry is kept
    streams["cam_b"] = FakeStream("cam_b", [still, still])
    assert step.capture(["cam_b"], countdown_s=0, progress=Progress()) == []
    data = json.loads(session.session_json_path().read_text(encoding="utf-8"))
    assert set(data["cameras"]) == {"cam_a", "cam_b"} and data["cameras"]["cam_b"]["warnings"] == []


def test_capture_warns_about_frozen_black_and_wrong_size_streams(tmp_path):
    session = PoseCalibrationSessionFolder.create(tmp_path)
    streams = {"frozen": FakeStream("frozen", [_scene()], frozen=True),
               "black": FakeStream("black", [np.zeros((180, 320, 3), np.uint8)]),
               "small": FakeStream("small", [_scene(160, 90)])}
    settings = {name: _settings(name) for name in streams}
    warnings = CameraCaptureStep(streams, settings, session, frame_gap_s=0.05).capture(list(streams), 0, Progress())
    text = "\n".join(warnings)
    assert "frozen: no new frame" in text
    assert "black: the frame is black" in text
    assert "small: frame is 160x90, config resolution is 320x180" in text
    assert set(session.captured_camera_ids()) == {"frozen", "black", "small"}      # warnings never block


def test_the_clock_box_is_left_out_of_the_motion_check(tmp_path):
    first = _scene(seed=3)
    second = first.copy()
    second[150:175, 0:120] = 250                                         # the burned-in clock ticked
    assert motion_fraction(first, second) > 0.005
    session = PoseCalibrationSessionFolder.create(tmp_path)
    settings = {"ottica": _settings("ottica", timestamp_box=(0, 148, 125, 30))}
    warnings = CameraCaptureStep({"ottica": FakeStream("ottica", [first, second])}, settings, session,
                                 frame_gap_s=0.05).capture(["ottica"], 0, Progress())
    assert warnings == []


def test_cancel_during_the_countdown(tmp_path):
    session = PoseCalibrationSessionFolder.create(tmp_path)
    step = CameraCaptureStep({"a": FakeStream("a", [_scene()])}, {"a": _settings("a")}, session)
    threading.Timer(0.2, step.cancel).start()
    begin = time.monotonic()
    with pytest.raises(CaptureCancelled):
        step.capture(["a"], countdown_s=10, progress=Progress())
    assert time.monotonic() - begin < 2 and session.completed_steps() == []
