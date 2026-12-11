"""Phase 2.4: ImagePointPickerWidget and PoseCalibrationWindow (Qt offscreen, no GPU or cameras).

The window is driven like a user would: clicks on the picker go through the same code as mouse
clicks (on_click with display pixels). The synthetic room of test_alignment gives known answers.
"""
import json
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5.QtCore import QPoint, QPointF, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from pose_calibration.image_point_picker import ImagePointPickerWidget
from pose_calibration.pose_calibration_window import PoseCalibrationWindow
from shared.camera_rig import CameraRig
from test_alignment import CAMERAS, POINTS, project_to_source, room  # noqa: F401  (room is a fixture)
from test_capture_step import FakeStream, _scene, _settings

APP = QApplication.instance() or QApplication([])


def _wait_until(condition, seconds=60.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        APP.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


def _job_done(window):
    return _wait_until(lambda: not window.controller.is_running() and window.cancel_button.isEnabled() is False)


def test_picker_reports_source_pixels_and_zoom_keeps_the_mouse_point():
    picker = ImagePointPickerWidget()
    picker.resize(640, 360)
    picker.set_image(np.zeros((180, 320, 3), np.uint8))          # fitted at 2 screen pixels per image pixel
    clicks = []
    picker.clicked.connect(lambda u, v: clicks.append((u, v)))
    QTest.mouseClick(picker, Qt.LeftButton, Qt.NoModifier, QPoint(201, 101))
    assert np.allclose(clicks[0], (100.5, 50.5))
    before = picker.to_image(QPointF(300, 150))
    picker.zoom_at(QPointF(300, 150), 4.0)
    assert np.allclose(picker.to_image(QPointF(300, 150)), before)
    QTest.mouseClick(picker, Qt.LeftButton, Qt.NoModifier, QPoint(5, 5))       # still inside the image
    QTest.mouseClick(picker, Qt.LeftButton, Qt.NoModifier, QPoint(300, 150))
    assert np.allclose(clicks[-1], before)
    picker.fit()
    QTest.mouseClick(picker, Qt.LeftButton, Qt.NoModifier, QPoint(10, 10))     # fitted: (5, 5) image pixels
    assert np.allclose(clicks[-1], (5.0, 5.0))
    picker.set_markers([("P1", 10, 10)])
    picker.grab()                                                             # paints without error


def _window(session, settings, streams=None):
    window = PoseCalibrationWindow(lambda: streams or {}, lambda: settings, {}, sessions_root=session.path.parent)
    window.show()
    return window


def _write_estimate_files(session):
    session.write_camera_captures({c: {"warnings": []} for c in CAMERAS})
    session.estimation_report_path().write_text(json.dumps(
        {"created": "test", "groups": {}, "warnings": []}), encoding="utf-8")


def test_whole_alignment_through_the_window(room):
    session, settings = room
    _write_estimate_files(session)
    window = _window(session, settings)
    window.set_session(session)
    window.step_list.setCurrentRow(2)
    page = window.alignment_page
    assert page.tabs.isEnabled() and page.alignment is not None

    # 1. reference points, all in insta_2 (labels P1, P2… are given in click order)
    page.reference_tab.camera_combo.setCurrentText("insta_2")
    for point in POINTS.values():
        page.reference_tab.on_click(*project_to_source("insta_2", point))
    assert [p.point_label for p in page.reference_picks] == list(POINTS)
    assert "usable" in page.reference_tab.status.text()
    page.reference_tab.on_click(1.0, 1.0)                     # the ceiling right above: fine, a new P9
    page.reference_tab.pick_list.setCurrentRow(8)
    page.reference_tab.delete_selected()
    assert len(page.reference_picks) == 8

    # 2. Ottica points: the selected row is the next point to place
    for label, point in POINTS.items():
        camera_id = next(c for c in ("ottica_1", "ottica_2") if project_to_source(c, point) is not None)
        page.ottica_tab.camera_combo.setCurrentText(camera_id)
        assert page.ottica_tab.pick_list.currentItem().data(Qt.UserRole) == label
        page.ottica_tab.on_click(*project_to_source(camera_id, point))
    assert [p.point_label for p in page.ottica_picks] == list(POINTS)
    assert "8 of 8" in page.ottica_tab.status.text()
    assert session.picks_path().is_file()

    # 3. align + overlay
    page.align()
    assert "Sim3 scale" in page.align_result.toPlainText() and "flagged" not in page.align_result.toPlainText()
    assert not page.overlay_label.pixmap().isNull()

    # 4. tape: P1–P2 fits the scale, two cameras check it
    from pose_calibration.alignment_step import TapeMeasurement
    for m in (TapeMeasurement("points", "P1", "P2", float(np.linalg.norm(POINTS["P1"] - POINTS["P2"])), "fit"),
              TapeMeasurement("cameras", "insta_1", "ottica_1",
                              float(np.linalg.norm(CAMERAS["insta_1"][:3, 3] - CAMERAS["ottica_1"][:3, 3])), "check")):
        page.add_measurement_row(m)
    page.apply_measurements()
    assert "check measurements pass" in page.scale_result.toPlainText()

    # 5. floor: found in the background, first candidate is the floor
    page.find_floor()
    assert _job_done(window)
    assert page.floor_list.count() > 0 and page.floor_list.item(0).text().startswith("FLOOR?")
    page.use_selected_floor()
    assert "floor set" in page.floor_status.text()

    # 6. rig.json, in the background
    page.write_rig()
    assert _job_done(window)
    rig = CameraRig.load(session.rig_path())
    origin = CAMERAS["insta_1"][:3, 3]                     # world origin = the origin camera's centre
    by_id = {entry.camera_id: entry for entry in rig.cameras}
    for camera_id, truth in CAMERAS.items():
        assert np.linalg.norm(by_id[camera_id].camera_to_world[:3, 3] - (truth[:3, 3] - origin)) < 0.01, camera_id
    assert "written" in page.write_result.toPlainText()
    window.close()


def test_refused_click_and_reopened_session_keeps_the_picks(room):
    session, settings = room
    _write_estimate_files(session)
    window = _window(session, settings)
    window.set_session(session)
    window.step_list.setCurrentRow(2)
    page = window.alignment_page
    page.reference_tab.camera_combo.setCurrentText("insta_1")
    page.reference_tab.on_click(*project_to_source("insta_1", POINTS["P1"]))
    page.ottica_tab.camera_combo.setCurrentText("ottica_1")
    page.ottica_tab.pick_list.setCurrentRow(0)
    page.ottica_tab.on_click(-5.0, 10.0)                     # outside the image: refused, with the reason shown
    assert page.ottica_tab.picker.message.startswith("✗ refused") and page.ottica_picks == []
    window.close()

    window = _window(session, settings)                       # a reopened session keeps its picks
    window.set_session(session)
    window.step_list.setCurrentRow(2)
    assert [p.point_label for p in window.alignment_page.reference_picks] == ["P1"]
    window.close()


def test_capture_page_runs_the_capture_in_the_background(tmp_path):
    settings = {"cam_a": _settings("cam_a"), "cam_b": _settings("cam_b")}
    streams = {c: FakeStream(c, [_scene(seed=1)] * 3) for c in settings}
    from pose_calibration.session_folder import PoseCalibrationSessionFolder
    window = PoseCalibrationWindow(lambda: streams, lambda: settings, {}, sessions_root=tmp_path)
    window.show()
    window.capture_page.countdown.setValue(0)
    window.capture_page.capture()
    assert window.controller.is_running()
    assert _job_done(window)
    session = window.session
    assert sorted(session.captured_camera_ids()) == ["cam_a", "cam_b"]
    assert window.capture_page.thumbnails.count() == 2
    assert "no warning" in window.capture_page.check_label.text()
    states = window.controller.refresh_states()
    assert states["capture"].name == "COMPLETED"
    # the Estimate page explains what is missing instead of failing (no model environments here)
    window.step_list.setCurrentRow(1)
    assert "model_environments" in window.estimate_page.info.text()
    assert isinstance(PoseCalibrationSessionFolder.open(session.path).read_session_json(), dict)
    window.close()
