"""Phase 2.4 / 2.6: ImagePointPickerWidget and PoseCalibrationWindow (Qt offscreen, no GPU or cameras).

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
from test_bundle_adjustment import EXTRA_POINTS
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
    tab = page.points_tab
    assert page.tabs.isEnabled() and page.alignment is not None

    # 1. every point in every camera that sees it (the room's frames are not resized: display = source)
    points = {**POINTS, **EXTRA_POINTS}
    for number, (label, point) in enumerate(points.items(), start=1):
        tab.new_point()
        assert tab.current_label() == f"P{number}"
        for camera_id in CAMERAS:
            pixel = project_to_source(camera_id, point)
            if pixel is not None:
                tab.camera_combo.setCurrentText(camera_id)
                tab.on_click(*pixel)
    truth = {f"P{n}": p for n, p in enumerate(points.values(), start=1)}
    # remove P1's click in ottica_1: the guide "P1?" shows where it is, then click it again
    tab.select("P1")
    tab.camera_combo.setCurrentText("ottica_1")
    tab.remove_click_here()
    expected = project_to_source("ottica_1", truth["P1"])
    assert np.linalg.norm(np.subtract(tab.guides[("P1", "ottica_1")], expected)) < 1.0
    tab.on_click(*expected)
    floor = [label for label, p in truth.items() if p[2] == 0.0]
    for row in range(tab.point_list.count()):
        item = tab.point_list.item(row)
        if item.data(Qt.UserRole) in floor:
            item.setCheckState(Qt.Checked)
    assert sorted(page.floor_labels) == sorted(floor)
    assert session.picks_path().is_file()

    # 2. tape: insta_1–insta_2 gives the metres, P1–P3 and insta_1–ottica_1 check them
    from pose_calibration.alignment_step import TapeMeasurement
    for m in (TapeMeasurement("cameras", "insta_1", "insta_2",
                              float(np.linalg.norm(CAMERAS["insta_1"][:3, 3] - CAMERAS["insta_2"][:3, 3])), "fit"),
              TapeMeasurement("points", "P1", "P3", float(np.linalg.norm(truth["P1"] - truth["P3"])), "check"),
              TapeMeasurement("cameras", "insta_1", "ottica_1",
                              float(np.linalg.norm(CAMERAS["insta_1"][:3, 3] - CAMERAS["ottica_1"][:3, 3])), "check")):
        page.add_measurement_row(m)

    # 3. solve, in the background
    page.solve()
    assert _job_done(window)
    assert "check measurements pass" in page.solve_result.toPlainText(), page.solve_result.toPlainText()

    # 4. floor from the ticked points
    page.level()
    assert "floor set" in page.floor_status.text()

    # 5. rig.json, in the background
    page.write_rig()
    assert _job_done(window)
    rig = CameraRig.load(session.rig_path())
    origin = CAMERAS["insta_1"][:3, 3]                     # world origin = the origin camera's centre
    by_id = {entry.camera_id: entry for entry in rig.cameras}
    for camera_id, truth_pose in CAMERAS.items():
        assert np.linalg.norm(by_id[camera_id].camera_to_world[:3, 3] - (truth_pose[:3, 3] - origin)) < 0.01, camera_id
    assert "written" in page.write_result.toPlainText()
    window.close()


def test_refused_click_and_reopened_session_keeps_the_clicks(room):
    session, settings = room
    _write_estimate_files(session)
    window = _window(session, settings)
    window.set_session(session)
    window.step_list.setCurrentRow(2)
    tab = window.alignment_page.points_tab
    tab.camera_combo.setCurrentText("insta_1")
    tab.on_click(*project_to_source("insta_1", POINTS["P1"]))          # no point selected: P1 is created
    tab.camera_combo.setCurrentText("ottica_1")
    tab.on_click(-5.0, 10.0)                                            # outside the image: refused, reason shown
    assert tab.picker.message.startswith("✗ refused")
    assert [(c.point_label, c.camera_id) for c in window.alignment_page.clicks] == [("P1", "insta_1")]
    page = window.alignment_page
    page.write_rig()                                                    # not solved: explains instead of failing
    assert "solve first" in page.write_result.toPlainText()
    window.close()

    window = _window(session, settings)                                 # a reopened session keeps its clicks
    window.set_session(session)
    window.step_list.setCurrentRow(2)
    assert [c.point_label for c in window.alignment_page.clicks] == ["P1"]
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
