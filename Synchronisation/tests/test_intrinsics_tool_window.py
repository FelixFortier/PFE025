"""The lens calibration window with a fake camera (offscreen Qt): capture, solve, field of view, save."""
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication

from gst_camera_stream import TimestampedFrame
from intrinsics.intrinsics_profile import CameraIntrinsicsProfile
from intrinsics.intrinsics_tool_window import IntrinsicsToolWindow
from shared.camera_settings import CameraSettings


def _board_frame(cols=7, rows=5, square=50, shift=(200, 150)):
    board = np.full(((rows + 1) * square, (cols + 1) * square), 255, np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                board[r * square:(r + 1) * square, c * square:(c + 1) * square] = 0
    frame = np.full((720, 1280), 230, np.uint8)
    frame[shift[1]:shift[1] + board.shape[0], shift[0]:shift[0] + board.shape[1]] = board
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


class FakeStream:
    camera_id = "ottica_4k_1"
    name = "Ottica 1"

    def __init__(self):
        self.frame = _board_frame()

    def latest_frame(self):
        return TimestampedFrame(frame=self.frame, ntp_timestamp=0.0, capture_monotonic=time.monotonic())


def _wait(app, window, seconds=10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        window._tick()
        if window._job is None:
            return
        time.sleep(0.02)
    raise AssertionError("background job did not finish")


def test_window_capture_field_of_view_and_save(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = {"ottica_4k_1": CameraSettings("ottica_4k_1", "Ottica 1", "Ottica 4K", "ndi", "perspective", (1280, 720),
                                              False, None, None, None, "highest", None, None),
                "insta": CameraSettings("insta", "Insta", "Insta", "rtsp", "equirect", (3840, 1920), True, None,
                                        90.0, -90.0, None, None, None)}
    saved = []
    window = IntrinsicsToolWindow({"ottica_4k_1": FakeStream()}, settings, app_folder=tmp_path,
                                  config_saver=lambda cid, rel: saved.append((cid, rel)))
    assert window.camera_list.count() == 1                    # panoramas are not listed
    window.cols_spin.setValue(7); window.rows_spin.setValue(5)
    _wait(app, window)
    window._tick()
    window.countdown_spin.setValue(1)
    window._on_capture_clicked()
    assert window._seconds_left() == 1 and "Cancel" in window.capture_button.text()
    window._on_capture_clicked()                                   # pressed again: cancelled
    assert window._countdown_end is None
    window._on_capture_clicked()
    end = time.monotonic() + 3
    while window._countdown_end is not None and time.monotonic() < end:
        window._tick(); app.processEvents(); time.sleep(0.05)
    assert window._countdown_end is None and window.capture_button.text() == "◉  Capture"
    _wait(app, window)
    assert len(window.calibrator.views) == 1 and len(list((tmp_path / "lens_profiles" / "ottica_4k_1_captures").glob("*.png"))) == 1

    window.fov_radio.setChecked(True); window.fov_spin.setValue(90.0); window.fov_kind.setCurrentText("horizontal")
    window._on_compute_manual()
    assert window.profile.source == "field_of_view" and abs(window.profile.fx - 640) < 1e-6
    window.note_edit.setText("zoom 1x")
    window._on_save()
    assert saved == [("ottica_4k_1", "lens_profiles/ottica_4k_1.json")]
    assert CameraIntrinsicsProfile.load(tmp_path / "lens_profiles" / "ottica_4k_1.json").note == "zoom 1x"
    window.close()
