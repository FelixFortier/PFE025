"""
pose_calibration_window.py – the pose calibration window (blocks 1–3), opened from the main app.

    session bar   New session / Open session…
    steps (left)  Capture → Estimate → Alignment, with their state (WorkflowController, from files)
    pages         CapturePage, EstimatePage, AlignmentPage (tabs: reference points, Ottica points,
                  align + overlay, measurements, floor + origin, write rig.json)
    bottom        progress, Cancel, the running step's output lines

Long jobs (capture, the models, ICP, floor search, writing the rig) run through the
WorkflowController in a background thread; the pages are disabled meanwhile. Everything else
is quick and runs directly. All logic lives in the step classes; this file only draws and wires.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QColor, QIcon, QImage, QPixmap
from PyQt5.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel,
                             QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                             QSpinBox, QSplitter, QStackedWidget, QTableWidget, QTabWidget, QVBoxLayout, QWidget)

from intrinsics.intrinsics_profile import load_lens_profile
from models.model_adapters import PanoVGGTAdapter, VGGTAdapter
from pose_calibration.alignment_step import RigAlignmentStep, TapeMeasurement
from pose_calibration.capture_step import CAPTURE_CHECKLIST, DEFAULT_COUNTDOWN_S, CameraCaptureStep
from pose_calibration.estimation_step import OTTICA_GROUP, PANORAMA_GROUP, PoseDepthEstimationStep
from pose_calibration.image_point_picker import ImagePointPickerWidget, bgr_to_qimage
from pose_calibration.session_folder import SESSIONS_FOLDER, PoseCalibrationSessionFolder
from shared.camera_settings import CameraSettings
from shared.external_tool_runner import ExternalToolRunner
from shared.image_preparation import FULL_RESOLUTION, CameraImagePreparer, load_static_mask, read_colour_image
from workflow.workflow_controller import StepState, WorkflowController, WorkflowStep

STATE_MARK = {StepState.LOCKED: "🔒", StepState.AVAILABLE: "○", StepState.RUNNING: "…", StepState.COMPLETED: "✓",
              StepState.STALE: "⚠"}
STEP_TITLES = {"capture": "1  Capture", "estimate": "2  Estimate", "alignment": "3  Alignment → rig.json"}
GOOD_POINTS_ADVICE = (
    "Good points: tape crosses, printed markers, room corners, wall/floor/ceiling junctions, the corners of fixed "
    "furniture. Avoid the edges of objects that stick out (the depth jumps there). Spread them in width, height "
    "and depth: 6–12 points. Pick them in a fixed order; switch cameras whenever a point is better seen elsewhere.")
OTTICA_COLOUR, DONE_COLOUR = QColor(80, 200, 255), QColor(120, 220, 120)


def _pixmap(image_bgr: np.ndarray, width: int) -> QPixmap:
    height = max(1, round(image_bgr.shape[0] * width / image_bgr.shape[1]))
    small = cv2.resize(image_bgr, (width, height), interpolation=cv2.INTER_AREA)
    return QPixmap.fromImage(bgr_to_qimage(small))


class PreparedFrames:
    """Each captured camera's frame as the model saw it, at full resolution (undistorted with the
    lens profile, Suometry eye cropped): what the user clicks on. Converts its pixel coordinates
    to the source-frame coordinates the alignment step uses, and back."""

    def __init__(self, session: PoseCalibrationSessionFolder, settings: dict[str, CameraSettings]):
        self.session, self.settings, self._cache = session, settings, {}

    def get(self, camera_id: str):
        if camera_id not in self._cache:
            settings = self.settings[camera_id]
            profile = load_lens_profile(settings) if not settings.is_panorama else None
            preparer = CameraImagePreparer(settings, load_static_mask(settings), profile)
            self._cache[camera_id] = preparer.prepare(read_colour_image(self.session.frame_path(camera_id)),
                                                      FULL_RESOLUTION)
        return self._cache[camera_id]

    def to_source(self, camera_id: str, u: float, v: float) -> tuple[float, float]:
        source = self.get(camera_id).record.output_to_source_pixel([[u, v]])[0]
        return float(source[0]), float(source[1])

    def to_display(self, camera_id: str, pixel_source: tuple[float, float]) -> tuple[float, float]:
        display = self.get(camera_id).record.source_to_output_pixel([pixel_source])[0]
        return float(display[0]), float(display[1])


# ── pages ────────────────────────────────────────────────────────────────────

class CapturePage(QWidget):
    def __init__(self, window: "PoseCalibrationWindow"):
        super().__init__()
        self.window = window
        layout = QHBoxLayout(self)
        left = QVBoxLayout()
        left.addWidget(QLabel("<b>Cameras</b> (tick the ones to capture)"))
        self.camera_list = QListWidget()
        left.addWidget(self.camera_list, 1)
        left.addWidget(QLabel("<b>Before capturing</b><br>" + "<br>".join(f"• {line}" for line in CAPTURE_CHECKLIST)))
        row = QHBoxLayout()
        self.countdown = QSpinBox()
        self.countdown.setRange(0, 60)
        self.countdown.setValue(int(DEFAULT_COUNTDOWN_S))
        self.countdown.setPrefix("Countdown ")
        self.countdown.setSuffix(" s")
        row.addWidget(self.countdown)
        self.check_button = QPushButton("Check streams")
        self.capture_button = QPushButton("📷  Capture ticked cameras")
        row.addWidget(self.check_button)
        row.addWidget(self.capture_button)
        left.addLayout(row)
        self.check_label = QLabel()
        self.check_label.setWordWrap(True)
        left.addWidget(self.check_label)
        layout.addLayout(left, 1)
        right = QVBoxLayout()
        right.addWidget(QLabel("<b>Captured frames</b> (tick a camera and capture again to retake it)"))
        self.thumbnails = QListWidget()
        self.thumbnails.setViewMode(QListWidget.IconMode)
        self.thumbnails.setIconSize(QSize(300, 160))
        self.thumbnails.setResizeMode(QListWidget.Adjust)
        self.thumbnails.setWordWrap(True)
        right.addWidget(self.thumbnails)
        layout.addLayout(right, 2)
        self.check_button.clicked.connect(self.check_streams)
        self.capture_button.clicked.connect(self.capture)

    def refresh(self) -> None:
        streams, settings = self.window.streams(), self.window.settings()
        ticked = {self.camera_list.item(i).data(Qt.UserRole) for i in range(self.camera_list.count())
                  if self.camera_list.item(i).checkState() == Qt.Checked}
        first_time = self.camera_list.count() == 0
        self.camera_list.clear()
        for camera_id, camera_settings in settings.items():
            live = camera_id in streams
            item = QListWidgetItem(f"{camera_settings.name}  ({camera_id}, {camera_settings.projection})"
                                   + ("" if live else "  — no live stream"))
            item.setData(Qt.UserRole, camera_id)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if (live and (first_time or camera_id in ticked)) else Qt.Unchecked)
            if not live:
                item.setFlags(item.flags() & ~Qt.ItemIsEnabled)
            self.camera_list.addItem(item)
        self.thumbnails.clear()
        session = self.window.session
        if session is None:
            return
        captured = session.read_session_json().get("cameras", {})
        for camera_id in session.captured_camera_ids():
            image = read_colour_image(session.frame_path(camera_id))
            warnings = captured[camera_id].get("warnings", [])
            item = QListWidgetItem(QIcon(_pixmap(image, 300)), f"{camera_id}" + (f"\n⚠ {warnings[0]}" if warnings else ""))
            item.setToolTip("\n".join(warnings) or "no warning")
            self.thumbnails.addItem(item)

    def ticked_cameras(self) -> list[str]:
        return [self.camera_list.item(i).data(Qt.UserRole) for i in range(self.camera_list.count())
                if self.camera_list.item(i).checkState() == Qt.Checked]

    def check_streams(self) -> None:
        step = CameraCaptureStep(self.window.streams(), self.window.settings(), self.window.session_or_new())
        warnings = step.check_streams(self.ticked_cameras())
        self.check_label.setText("✓ all ticked streams look fine" if not warnings else "⚠ " + "<br>⚠ ".join(warnings))

    def capture(self) -> None:
        camera_ids = self.ticked_cameras()
        if not camera_ids:
            self.check_label.setText("Tick at least one camera.")
            return
        session = self.window.session_or_new()
        step = CameraCaptureStep(self.window.streams(), self.window.settings(), session)
        countdown = float(self.countdown.value())
        self.window.run_job("capture", lambda progress: step.capture(camera_ids, countdown, progress),
                            self.capture_done, cancel=step.cancel)

    def capture_done(self, warnings) -> None:
        self.check_label.setText("✓ captured, no warning" if not warnings else "⚠ " + "<br>⚠ ".join(warnings))
        self.refresh()


class EstimatePage(QWidget):
    def __init__(self, window: "PoseCalibrationWindow"):
        super().__init__()
        self.window = window
        layout = QVBoxLayout(self)
        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.run_button = QPushButton("▶  Estimate poses and depth (PanoVGGT for the panoramas, VGGT for the Otticas)")
        layout.addWidget(self.run_button)
        self.result = QPlainTextEdit()
        self.result.setReadOnly(True)
        layout.addWidget(self.result, 1)
        self.run_button.clicked.connect(self.run)

    def _step(self) -> PoseDepthEstimationStep | str:
        environments = self.window.model_environments
        missing = [name for name in ("panovggt", "vggt") if name not in environments]
        if missing:
            return f"config.json model_environments lacks: {', '.join(missing)}"
        adapters = {PANORAMA_GROUP: PanoVGGTAdapter(environments["panovggt"]), OTTICA_GROUP: VGGTAdapter(environments["vggt"])}
        return PoseDepthEstimationStep(self.window.session, self.window.settings(), adapters, ExternalToolRunner())

    def refresh(self) -> None:
        session = self.window.session
        if session is None:
            self.info.setText("Create or open a session first.")
            return
        step = self._step()
        if isinstance(step, str):
            self.info.setText("⚠ " + step)
            return
        groups = step.camera_groups()
        text = "<br>".join(f"<b>{name}</b>: {', '.join(ids)}" for name, ids in groups.items()) or "nothing captured yet"
        warnings = step.check_session()
        self.info.setText(text + ("<br>⚠ " + "<br>⚠ ".join(warnings) if warnings else ""))
        report = session.estimation_report_path()
        if report.is_file():
            import json
            data = json.loads(report.read_text(encoding="utf-8"))
            lines = [f"Estimated {data['created']}"]
            for name, group in data["groups"].items():
                lines.append(f"{name}: {', '.join(group['camera_ids'])}; median depth "
                             + ", ".join(f"{d:.2f}" if d is not None else "-" for d in group["median_depth"]))
            lines += [f"⚠ {w}" for w in data["warnings"]]
            self.result.setPlainText("\n".join(lines))
        else:
            self.result.setPlainText("")

    def run(self) -> None:
        step = self._step()
        if isinstance(step, str):
            QMessageBox.warning(self, "Estimate", step)
            return
        self.window.run_job("estimate", step.run_all, self.estimated, cancel=step.cancel)

    def estimated(self, warnings) -> None:
        self.window.alignment_page.alignment = None          # reload the new estimate on the alignment page
        self.window.refresh_all()


class PickingTab(QWidget):
    """One picking (reference or Ottica): camera choice, the image, the list of picks."""

    def __init__(self, page: "AlignmentPage", group_name: str):
        super().__init__()
        self.page, self.group_name = page, group_name
        layout = QHBoxLayout(self)
        left = QVBoxLayout()
        self.camera_combo = QComboBox()
        left.addWidget(self.camera_combo)
        self.picker = ImagePointPickerWidget()
        left.addWidget(self.picker, 1)
        layout.addLayout(left, 3)
        right = QVBoxLayout()
        advice = QLabel(GOOD_POINTS_ADVICE if group_name == PANORAMA_GROUP else
                        "Click the SAME points, in the SAME order, in the Ottica images. The point to place next is "
                        "selected in the list below (select another one to place or move it).")
        advice.setWordWrap(True)
        right.addWidget(advice)
        self.pick_list = QListWidget()
        if group_name == OTTICA_GROUP:
            self.pick_list.setIconSize(QSize(120, 120))
        right.addWidget(self.pick_list, 1)
        buttons = QHBoxLayout()
        self.delete_button = QPushButton("Delete selected")
        buttons.addWidget(self.delete_button)
        right.addLayout(buttons)
        self.status = QLabel()
        self.status.setWordWrap(True)
        right.addWidget(self.status)
        layout.addLayout(right, 1)
        self.camera_combo.currentIndexChanged.connect(self.show_camera)
        self.picker.clicked.connect(self.on_click)
        self.delete_button.clicked.connect(self.delete_selected)

    def picks(self):
        return self.page.reference_picks if self.group_name == PANORAMA_GROUP else self.page.ottica_picks

    def fill_cameras(self, camera_ids: list[str]) -> None:
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        self.camera_combo.addItems(camera_ids)
        self.camera_combo.blockSignals(False)
        self.show_camera()

    def current_camera(self) -> str | None:
        return self.camera_combo.currentText() or None

    def show_camera(self) -> None:
        camera_id = self.current_camera()
        if camera_id is None:
            self.picker.set_image(None)
            return
        prepared = self.page.frames.get(camera_id)
        self.picker.set_image(prepared.image_bgr, prepared.valid_mask)
        self.update_markers()

    def update_markers(self) -> None:
        camera_id = self.current_camera()
        markers = []
        for pick in self.picks():
            if pick.camera_id == camera_id:
                u, v = self.page.frames.to_display(camera_id, pick.pixel_full_res)
                markers.append((pick.point_label, u, v, OTTICA_COLOUR if self.group_name == OTTICA_GROUP else DONE_COLOUR))
        self.picker.set_markers(markers)

    def refresh_list(self) -> None:
        self.pick_list.clear()
        if self.group_name == PANORAMA_GROUP:
            for pick in self.page.reference_picks:
                self.pick_list.addItem(f"{pick.point_label}   {pick.camera_id}   "
                                       f"({pick.pixel_full_res[0]:.0f}, {pick.pixel_full_res[1]:.0f})")
            usable, warnings = self.page.alignment.check_picks(self.page.reference_picks)
            self.status.setText(("✓ usable" if usable else "✗ not usable yet") +
                                ("" if not warnings else "<br>⚠ " + "<br>⚠ ".join(warnings)))
        else:
            placed = {p.point_label: p for p in self.page.ottica_picks}
            next_row = None
            for row, reference in enumerate(self.page.reference_picks):
                done = placed.get(reference.point_label)
                item = QListWidgetItem(QIcon(self.page.reminder(reference)),
                                       f"{reference.point_label}  " + (f"✓ {done.camera_id}" if done else "to place"))
                item.setData(Qt.UserRole, reference.point_label)
                self.pick_list.addItem(item)
                if done is None and next_row is None:
                    next_row = row
            if next_row is not None:
                self.pick_list.setCurrentRow(next_row)
            self.status.setText(f"{len(placed)} of {len(self.page.reference_picks)} points placed")
        self.update_markers()

    def on_click(self, u: float, v: float) -> None:
        camera_id = self.current_camera()
        source = self.page.frames.to_source(camera_id, u, v)
        if self.group_name == PANORAMA_GROUP:
            numbers = [int(p.point_label[1:]) for p in self.page.reference_picks if p.point_label[1:].isdigit()]
            label = f"P{max(numbers, default=0) + 1}"
        else:
            item = self.pick_list.currentItem()
            if item is None:
                self.picker.set_message("Pick the reference points first.")
                return
            label = item.data(Qt.UserRole)
        pick = self.page.alignment.point_from_click(label, camera_id, source)
        if isinstance(pick, str):
            self.picker.set_message(f"✗ refused: {pick}")
            return
        self.picker.set_message(f"✓ {label} placed")
        picks = self.picks()
        picks[:] = [p for p in picks if p.point_label != label] + [pick]
        if self.group_name == OTTICA_GROUP:
            order = [p.point_label for p in self.page.reference_picks]
            picks.sort(key=lambda p: order.index(p.point_label) if p.point_label in order else len(order))
        self.page.picks_changed()

    def delete_selected(self) -> None:
        row = self.pick_list.currentRow()
        if row < 0:
            return
        if self.group_name == PANORAMA_GROUP:
            label = self.page.reference_picks[row].point_label
            del self.page.reference_picks[row]
            self.page.ottica_picks[:] = [p for p in self.page.ottica_picks if p.point_label != label]
        else:
            label = self.pick_list.item(row).data(Qt.UserRole)
            self.page.ottica_picks[:] = [p for p in self.page.ottica_picks if p.point_label != label]
        self.page.picks_changed()


class AlignmentPage(QWidget):
    def __init__(self, window: "PoseCalibrationWindow"):
        super().__init__()
        self.window = window
        self.alignment: RigAlignmentStep | None = None
        self.frames: PreparedFrames | None = None
        self.reference_picks, self.ottica_picks = [], []
        self.floor_candidates, self.floor_clicks = [], []
        layout = QVBoxLayout(self)
        self.info = QLabel()
        layout.addWidget(self.info)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self.reference_tab = PickingTab(self, PANORAMA_GROUP)
        self.ottica_tab = PickingTab(self, OTTICA_GROUP)
        self.tabs.addTab(self.reference_tab, "1  Reference points")
        self.tabs.addTab(self.ottica_tab, "2  Ottica points")
        self.tabs.addTab(self._build_align_tab(), "3  Align + overlay")
        self.tabs.addTab(self._build_measurements_tab(), "4  Tape measurements")
        self.tabs.addTab(self._build_floor_tab(), "5  Floor + origin")
        self.tabs.addTab(self._build_write_tab(), "6  Write rig.json")

    # ── building ──
    def _build_align_tab(self) -> QWidget:
        tab = QWidget()
        layout = QHBoxLayout(tab)
        left = QVBoxLayout()
        self.align_button = QPushButton("Align the Ottica group to the reference")
        self.icp_button = QPushButton("Refine with ICP (kept only if the picks fit better)")
        left.addWidget(self.align_button)
        left.addWidget(self.icp_button)
        self.align_result = QPlainTextEdit()
        self.align_result.setReadOnly(True)
        left.addWidget(self.align_result, 1)
        layout.addLayout(left, 1)
        right = QVBoxLayout()
        self.overlay_combo = QComboBox()
        right.addWidget(QLabel("Reference cloud drawn into the Ottica image: it should line up with the room"))
        right.addWidget(self.overlay_combo)
        self.overlay_label = QLabel()
        self.overlay_label.setAlignment(Qt.AlignCenter)
        self.overlay_label.setMinimumSize(520, 300)
        right.addWidget(self.overlay_label, 1)
        layout.addLayout(right, 2)
        self.align_button.clicked.connect(self.align)
        self.icp_button.clicked.connect(self.refine)
        self.overlay_combo.currentIndexChanged.connect(self.show_overlay)
        return tab

    def _build_measurements_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel("Distances measured with the tape. <b>points</b>: two picked reference points (P1, P4…); "
                      "<b>cameras</b>: two camera ids, measured to the FRONT OF THE LENS. Role <b>fit</b> sets the "
                      "scale (at least one); <b>check</b> only verifies it (include one with an Ottica camera).")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.measurement_table = QTableWidget(0, 5)
        self.measurement_table.setHorizontalHeaderLabels(["kind", "first", "second", "metres", "role"])
        self.measurement_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.measurement_table, 1)
        row = QHBoxLayout()
        add, remove, apply = QPushButton("Add"), QPushButton("Remove selected"), QPushButton("Apply + save")
        for button in (add, remove, apply):
            row.addWidget(button)
        layout.addLayout(row)
        self.scale_result = QPlainTextEdit()
        self.scale_result.setReadOnly(True)
        self.scale_result.setMaximumHeight(160)
        layout.addWidget(self.scale_result)
        add.clicked.connect(lambda: self.add_measurement_row(TapeMeasurement("points", "", "", 1.0, "fit")))
        remove.clicked.connect(lambda: self.measurement_table.removeRow(self.measurement_table.currentRow()))
        apply.clicked.connect(self.apply_measurements)
        return tab

    def _build_floor_tab(self) -> QWidget:
        tab = QWidget()
        layout = QHBoxLayout(tab)
        left = QVBoxLayout()
        self.find_floor_button = QPushButton("Find floor planes")
        left.addWidget(self.find_floor_button)
        self.floor_list = QListWidget()
        left.addWidget(self.floor_list, 1)
        self.use_floor_button = QPushButton("Use the selected plane as the floor")
        left.addWidget(self.use_floor_button)
        left.addWidget(QLabel("…or click 3+ floor points in the image, then:"))
        self.use_clicks_button = QPushButton("Use the clicked floor points")
        self.clear_clicks_button = QPushButton("Clear clicked points")
        left.addWidget(self.use_clicks_button)
        left.addWidget(self.clear_clicks_button)
        left.addWidget(QLabel("Origin camera (world x = its heading):"))
        self.origin_combo = QComboBox()
        left.addWidget(self.origin_combo)
        self.floor_status = QLabel()
        self.floor_status.setWordWrap(True)
        left.addWidget(self.floor_status)
        layout.addLayout(left, 1)
        right = QVBoxLayout()
        self.floor_camera_combo = QComboBox()
        right.addWidget(self.floor_camera_combo)
        self.floor_picker = ImagePointPickerWidget()
        right.addWidget(self.floor_picker, 1)
        layout.addLayout(right, 2)
        self.find_floor_button.clicked.connect(self.find_floor)
        self.use_floor_button.clicked.connect(self.use_selected_floor)
        self.use_clicks_button.clicked.connect(self.use_floor_clicks)
        self.clear_clicks_button.clicked.connect(self.clear_floor_clicks)
        self.floor_camera_combo.currentIndexChanged.connect(self.show_floor_camera)
        self.floor_picker.clicked.connect(self.floor_click)
        self.origin_combo.currentIndexChanged.connect(self.choose_origin)
        return tab

    def _build_write_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.write_button = QPushButton("💾  Write rig.json")
        layout.addWidget(self.write_button)
        self.write_result = QPlainTextEdit()
        self.write_result.setReadOnly(True)
        layout.addWidget(self.write_result, 1)
        self.write_button.clicked.connect(self.write_rig)
        return tab

    # ── loading ──
    def refresh(self) -> None:
        session = self.window.session
        if session is None or not session.estimation_report_path().is_file():
            self.alignment = None
            self.info.setText("Run Estimate first.")
            self.tabs.setEnabled(False)
            return
        self.tabs.setEnabled(True)
        if self.alignment is not None and self.alignment.session.path == session.path:
            return
        self.alignment = RigAlignmentStep(session, self.window.settings())
        self.frames = PreparedFrames(session, self.window.settings())
        self.reference_picks, self.ottica_picks = self.alignment.load_picks()
        self.floor_candidates, self.floor_clicks = [], []
        reference_ids = self.alignment.reference.camera_ids
        ottica_ids = self.alignment.ottica.camera_ids if self.alignment.ottica is not None else []
        self.info.setText(f"Reference (panoramas): {', '.join(reference_ids)}    Ottica group: "
                          f"{', '.join(ottica_ids) or 'none'}")
        self.reference_tab.fill_cameras(reference_ids)
        self.ottica_tab.fill_cameras(ottica_ids)
        for index in (1, 2):
            self.tabs.setTabEnabled(index, bool(ottica_ids))
        self.overlay_combo.blockSignals(True)
        self.overlay_combo.clear()
        self.overlay_combo.addItems(ottica_ids)
        self.overlay_combo.blockSignals(False)
        self.floor_camera_combo.blockSignals(True)
        self.floor_camera_combo.clear()
        self.floor_camera_combo.addItems(reference_ids + ottica_ids)
        self.floor_camera_combo.blockSignals(False)
        self.show_floor_camera()
        self.origin_combo.blockSignals(True)
        self.origin_combo.clear()
        plain = [c for c in reference_ids if self.window.settings()[c].projection == "equirect"]
        self.origin_combo.addItems(plain)
        self.origin_combo.setCurrentText(self.alignment.origin_camera_id)
        self.origin_combo.blockSignals(False)
        self.measurement_table.setRowCount(0)
        for measurement in self.alignment.load_measurements():
            self.add_measurement_row(measurement)
        self.picks_changed(save=False)
        if self.ottica_picks and len(self.ottica_picks) == len(self.reference_picks) >= 3:
            self.align()

    def reminder(self, pick) -> QPixmap:
        """A 160×160 crop of the reference image around a pick, with its cross."""
        prepared = self.frames.get(pick.camera_id)
        u, v = self.frames.to_display(pick.camera_id, pick.pixel_full_res)
        image = cv2.copyMakeBorder(prepared.image_bgr, 80, 80, 80, 80, cv2.BORDER_CONSTANT)
        x, y = int(u) + 80, int(v) + 80
        crop = image[y - 80:y + 80, x - 80:x + 80].copy()
        cv2.drawMarker(crop, (80, 80), (0, 215, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(crop, pick.point_label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)
        return _pixmap(crop, 120)

    def picks_changed(self, save: bool = True) -> None:
        if save:
            self.alignment.save_picks(self.reference_picks, self.ottica_picks)
        self.reference_tab.refresh_list()
        self.ottica_tab.refresh_list()

    # ── align ──
    def align(self) -> None:
        try:
            result = self.alignment.align_ottica_group(self.reference_picks, self.ottica_picks)
        except ValueError as error:
            self.align_result.setPlainText(f"✗ {error}")
            return
        self.show_alignment(result)

    def show_alignment(self, result) -> None:
        lines = [f"Sim3 scale {result.scale:.4f}" + ("   (refined with ICP)" if result.refined_with_icp else ""),
                 "Pick residuals, % of the reference camera-to-point distance:"]
        lines += [f"  {label}: {value:.2f} %" + ("   ← flagged" if label in result.flagged_labels else "")
                  for label, value in result.residuals_by_label.items()]
        lines += ["By Ottica camera:"] + [f"  {c}: {v:.2f} %" for c, v in result.residuals_by_camera.items()]
        if result.icp_summary:
            s = result.icp_summary
            lines.append(f"ICP: cloud rms {s['rms_before']:.4f} → {s['rms_after']:.4f}, picks "
                         f"{s['pick_residual_before_pct']:.2f} % → {s['pick_residual_after_pct']:.2f} %")
        lines += [f"⚠ {w}" for w in result.warnings]
        self.align_result.setPlainText("\n".join(lines))
        self.show_overlay()

    def refine(self) -> None:
        if self.alignment is None or self.alignment.alignment is None:
            self.align_result.setPlainText("Align first.")
            return
        self.window.run_job("alignment", lambda progress: self.alignment.refine_with_icp(), self.show_alignment)

    def show_overlay(self) -> None:
        camera_id = self.overlay_combo.currentText()
        if not camera_id or self.alignment is None or self.alignment.alignment is None:
            self.overlay_label.clear()
            return
        image = self.alignment.reference_cloud_overlay(camera_id)
        self.overlay_label.setPixmap(QPixmap.fromImage(bgr_to_qimage(image)))

    # ── measurements ──
    def add_measurement_row(self, measurement: TapeMeasurement) -> None:
        row = self.measurement_table.rowCount()
        self.measurement_table.insertRow(row)
        kind = QComboBox()
        kind.addItems(["points", "cameras"])
        kind.setCurrentText(measurement.kind)
        self.measurement_table.setCellWidget(row, 0, kind)
        for column, text in ((1, measurement.first), (2, measurement.second)):
            self.measurement_table.setItem(row, column, _table_item(text))
        metres = QDoubleSpinBox()
        metres.setRange(0.0, 100.0)
        metres.setDecimals(3)
        metres.setSuffix(" m")
        metres.setValue(measurement.metres)
        self.measurement_table.setCellWidget(row, 3, metres)
        role = QComboBox()
        role.addItems(["fit", "check"])
        role.setCurrentText(measurement.role)
        self.measurement_table.setCellWidget(row, 4, role)

    def table_measurements(self) -> list[TapeMeasurement]:
        measurements = []
        for row in range(self.measurement_table.rowCount()):
            first = self.measurement_table.item(row, 1).text().strip() if self.measurement_table.item(row, 1) else ""
            second = self.measurement_table.item(row, 2).text().strip() if self.measurement_table.item(row, 2) else ""
            measurements.append(TapeMeasurement(self.measurement_table.cellWidget(row, 0).currentText(), first, second,
                                                self.measurement_table.cellWidget(row, 3).value(),
                                                self.measurement_table.cellWidget(row, 4).currentText()))
        return measurements

    def apply_measurements(self) -> None:
        measurements = self.table_measurements()
        self.alignment.save_measurements(measurements)
        try:
            result = self.alignment.apply_metric_scale(measurements)
        except (ValueError, KeyError) as error:
            self.scale_result.setPlainText(f"✗ {error}")
            return
        lines = [f"{result.metres_per_unit:.4f} m per reference unit (median ratio {result.median_ratio:.4f})"]
        lines += [f"  {name}: {value:+.2f} %" for name, value in result.deviation_by_measurement.items()]
        lines.append({True: "✓ check measurements pass", False: "✗ a check measurement is off by more than 3 %",
                      None: "no check measurement"}[result.check_passed])
        lines += [f"⚠ {w}" for w in result.warnings]
        self.scale_result.setPlainText("\n".join(lines))

    # ── floor ──
    def find_floor(self) -> None:
        if self.alignment.scale is None:
            self.floor_status.setText("Apply the tape measurements first (tab 4).")
            return
        self.window.run_job("alignment", lambda progress: self.alignment.find_floor_candidates(), self.show_floor_candidates)

    def show_floor_candidates(self, candidates) -> None:
        self.floor_candidates = candidates
        self.floor_list.clear()
        up = self.alignment.up_hint()
        k = self.alignment.scale.metres_per_unit
        centres = self.alignment.reference.camera_to_world[:, :3, 3] * k
        for candidate in candidates:
            heights = ", ".join(f"{candidate.height_of(c):.2f}" for c in centres)
            floor_like = candidate.normal @ up > 0.9 and candidate.below_cameras
            self.floor_list.addItem(f"{'FLOOR? ' if floor_like else ''}tilt {np.degrees(np.arccos(np.clip(candidate.normal @ up, -1, 1))):.1f}°, "
                                    f"{candidate.inlier_count} points, cameras {heights} m above it")
        if candidates:
            self.floor_list.setCurrentRow(0)

    def use_selected_floor(self) -> None:
        row = self.floor_list.currentRow()
        if row < 0:
            return
        self._level(self.floor_candidates[row])

    def _level(self, plane) -> None:
        warnings = self.alignment.level_floor(plane)
        self.floor_status.setText(f"✓ floor set ({plane.source})" + ("<br>⚠ " + "<br>⚠ ".join(warnings) if warnings else ""))

    def show_floor_camera(self) -> None:
        camera_id = self.floor_camera_combo.currentText()
        if not camera_id or self.frames is None:
            return
        prepared = self.frames.get(camera_id)
        self.floor_picker.set_image(prepared.image_bgr, prepared.valid_mask)
        self.floor_picker.set_markers([(f"F{i + 1}", *self.frames.to_display(c, p))
                                       for i, (c, p) in enumerate(self.floor_clicks) if c == camera_id])

    def floor_click(self, u: float, v: float) -> None:
        camera_id = self.floor_camera_combo.currentText()
        self.floor_clicks.append((camera_id, self.frames.to_source(camera_id, u, v)))
        self.show_floor_camera()

    def use_floor_clicks(self) -> None:
        if self.alignment.scale is None:
            self.floor_status.setText("Apply the tape measurements first (tab 4).")
            return
        plane = self.alignment.level_from_floor_clicks(self.floor_clicks)
        if isinstance(plane, str):
            self.floor_status.setText(f"✗ {plane}")
            return
        self._level(plane)

    def clear_floor_clicks(self) -> None:
        self.floor_clicks = []
        self.show_floor_camera()

    def choose_origin(self) -> None:
        if self.alignment is not None and self.origin_combo.currentText():
            self.alignment.choose_origin_camera(self.origin_combo.currentText())

    # ── rig ──
    def write_rig(self) -> None:
        self.window.run_job("alignment", lambda progress: self.alignment.write_rig(), self.rig_written)

    def rig_written(self, rig) -> None:
        lines = [f"✓ written {self.window.session.rig_path()}", f"floor_z {rig.floor_z:.3f} m, origin {rig.reference_camera_id}",
                 "Camera centres (x forward, y left, z up, metres):"]
        lines += [f"  {e.camera_id}: " + ", ".join(f"{x:+.3f}" for x in e.camera_to_world[:3, 3]) for e in rig.cameras]
        lines.append(f"merged cloud: {self.window.session.alignment_folder() / 'merged.ply'}")
        self.write_result.setPlainText("\n".join(lines))


def _table_item(text: str):
    from PyQt5.QtWidgets import QTableWidgetItem
    return QTableWidgetItem(text)


# ── window ───────────────────────────────────────────────────────────────────

class PoseCalibrationWindow(QWidget):
    def __init__(self, stream_provider: Callable[[], dict], settings_provider: Callable[[], dict[str, CameraSettings]],
                 model_environments: dict, sessions_root: Path = SESSIONS_FOLDER, parent=None):
        """stream_provider: {camera_id: live stream} at call time (the main app may restart its
        streams); settings_provider: the cameras' CameraSettings; model_environments: from config."""
        super().__init__(parent)
        self.setWindowTitle("Pose calibration")
        self.resize(1500, 900)
        self._stream_provider, self._settings_provider = stream_provider, settings_provider
        self.model_environments = model_environments
        self.sessions_root = Path(sessions_root)
        self.session: PoseCalibrationSessionFolder | None = None
        self.controller: WorkflowController | None = None
        self._on_done: Callable | None = None

        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.new_button, self.open_button = QPushButton("New session"), QPushButton("Open session…")
        self.session_label = QLabel("No session")
        for widget in (self.new_button, self.open_button, self.session_label):
            bar.addWidget(widget)
        bar.addStretch(1)
        layout.addLayout(bar)
        splitter = QSplitter(Qt.Horizontal)
        self.step_list = QListWidget()
        self.step_list.setMinimumWidth(200)
        self.step_list.setMaximumWidth(260)
        self.step_list.setSelectionMode(QAbstractItemView.SingleSelection)
        for step_id in STEP_TITLES:
            self.step_list.addItem(STEP_TITLES[step_id])
        splitter.addWidget(self.step_list)
        self.pages = QStackedWidget()
        self.capture_page, self.estimate_page, self.alignment_page = CapturePage(self), EstimatePage(self), AlignmentPage(self)
        for page in (self.capture_page, self.estimate_page, self.alignment_page):
            self.pages.addWidget(page)
        splitter.addWidget(self.pages)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)
        bottom = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.status = QLabel()
        self.cancel_button = QPushButton("✕  Cancel")
        self.cancel_button.setEnabled(False)
        bottom.addWidget(self.progress, 1)
        bottom.addWidget(self.status, 2)
        bottom.addWidget(self.cancel_button)
        layout.addLayout(bottom)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(110)
        self.log.setMaximumBlockCount(2000)
        layout.addWidget(self.log)

        self.new_button.clicked.connect(self.new_session)
        self.open_button.clicked.connect(self.open_session_dialog)
        self.cancel_button.clicked.connect(lambda: self.controller and self.controller.cancel())
        self.step_list.currentRowChanged.connect(self.show_page)
        self.step_list.setCurrentRow(0)
        self.capture_page.refresh()

    # ── providers ──
    def streams(self) -> dict:
        return self._stream_provider()

    def settings(self) -> dict[str, CameraSettings]:
        return self._settings_provider()

    # ── sessions ──
    def new_session(self) -> PoseCalibrationSessionFolder:
        self.set_session(PoseCalibrationSessionFolder.create(self.sessions_root))
        return self.session

    def session_or_new(self) -> PoseCalibrationSessionFolder:
        return self.session if self.session is not None else self.new_session()

    def open_session_dialog(self) -> None:
        self.sessions_root.mkdir(parents=True, exist_ok=True)
        folder = QFileDialog.getExistingDirectory(self, "Open a pose calibration session", str(self.sessions_root))
        if folder:
            self.set_session(PoseCalibrationSessionFolder.open(Path(folder)))

    def set_session(self, session: PoseCalibrationSessionFolder) -> None:
        if self.controller is not None and self.controller.is_running():
            QMessageBox.warning(self, "Pose calibration", "Wait for the running step to end (or cancel it).")
            return
        self.session = session
        steps = [WorkflowStep("capture", "Capture", lambda: [], lambda: [session.session_json_path()]),
                 WorkflowStep("estimate", "Estimate", lambda: [session.session_json_path()],
                              lambda: [session.estimation_report_path()]),
                 WorkflowStep("alignment", "Alignment", lambda: [session.estimation_report_path()],
                              lambda: [session.rig_path()])]
        self.controller = WorkflowController(steps, session, self)
        self.controller.states_changed.connect(self.show_states)
        self.controller.step_progress.connect(lambda step_id, pct, msg: (self.progress.setValue(pct), self.status.setText(msg)))
        self.controller.step_log.connect(lambda step_id, line: self.log.appendPlainText(line))
        self.controller.step_finished.connect(self.job_finished)
        self.controller.step_failed.connect(self.job_failed)
        self.controller.step_cancelled.connect(self.job_cancelled)
        self.session_label.setText(f"Session: {session.path}")
        self.alignment_page.alignment = None
        self.show_states(self.controller.refresh_states())
        self.refresh_all()

    def show_states(self, states: dict) -> None:
        for row, step_id in enumerate(STEP_TITLES):
            state = states.get(step_id, StepState.AVAILABLE)
            self.step_list.item(row).setText(f"{STATE_MARK[state]}  {STEP_TITLES[step_id]}")

    def show_page(self, row: int) -> None:
        self.pages.setCurrentIndex(max(0, row))
        self.refresh_all()

    def refresh_all(self) -> None:
        page = self.pages.currentWidget()
        if page is not None:
            page.refresh()

    # ── jobs ──
    def run_job(self, step_id: str, job: Callable, on_done: Callable, cancel: Callable | None = None) -> None:
        if self.controller is None:
            self.session_or_new()
        self._on_done = on_done
        self.log.clear()
        started, reason = self.controller.run(step_id, job, cancel)
        if not started:
            self._on_done = None
            QMessageBox.warning(self, "Pose calibration", reason)
            return
        self.pages.setEnabled(False)
        self.step_list.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.setValue(0)

    def _job_ended(self) -> None:
        self.pages.setEnabled(True)
        self.step_list.setEnabled(True)
        self.cancel_button.setEnabled(False)

    def job_finished(self, step_id: str, result) -> None:
        self._job_ended()
        callback, self._on_done = self._on_done, None
        self.progress.setValue(100)
        if callback is not None:
            callback(result)

    def job_failed(self, step_id: str, message: str) -> None:
        self._job_ended()
        self._on_done = None
        self.status.setText(f"✗ {message}")
        QMessageBox.warning(self, "Pose calibration", f"{STEP_TITLES[step_id]} failed:\n{message}\n\n(see the log below)")

    def job_cancelled(self, step_id: str) -> None:
        self._job_ended()
        self._on_done = None
        self.status.setText("Cancelled")

    def closeEvent(self, event) -> None:
        if self.controller is not None and self.controller.is_running():
            self.controller.cancel()
            self.controller.wait(10000)
        super().closeEvent(event)
