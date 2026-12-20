"""
pose_calibration_window.py – the pose calibration window (blocks 1–3), opened from the main app.

    session bar   New session / Open session…
    steps (left)  Capture → Estimate → Alignment, with their state (WorkflowController, from files)
    pages         CapturePage, EstimatePage, AlignmentPage (tabs: points clicked in every camera,
                  tape measurements, solve (bundle adjustment), floor + origin, write rig.json)
    bottom        progress, Cancel, the running step's output lines

Long jobs (capture, the models, the solve, writing the rig) run through the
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
from pose_calibration.alignment_step import PointClick, RigAlignmentStep, TapeMeasurement, duplicate_tapes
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
    "Click each point in EVERY camera that sees it (2+ Instas, and the Otticas). Select a point in the list, "
    "click it, change camera, click it again. 'P3?' shows where it should be. Good points: sharp corners you can "
    "find exactly in every view (tape crosses, markers, furniture corners), zoomed in to ~1 px. Aim for ~20, "
    "6+ per Ottica, spread over every wall, the floor and different heights: points on one wall give a wrong "
    "rig that still fits well.")
DONE_COLOUR, SELECTED_COLOUR, GUIDE_COLOUR = QColor(120, 220, 120), QColor(255, 215, 0), QColor(255, 140, 60)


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


class PointsTab(QWidget):
    """2.6 picking: each point (P1, P2…) clicked in EVERY camera that sees it. Once a point has two
    clicks, where it should be in the other cameras is drawn as 'P3?' (a guide, not a click)."""

    def __init__(self, page: "AlignmentPage"):
        super().__init__()
        self.page = page
        self.guides: dict[tuple[str, str], tuple[float, float]] = {}
        layout = QHBoxLayout(self)
        left = QVBoxLayout()
        self.camera_combo = QComboBox()
        left.addWidget(self.camera_combo)
        self.picker = ImagePointPickerWidget()
        left.addWidget(self.picker, 1)
        layout.addLayout(left, 3)
        right = QVBoxLayout()
        advice = QLabel(GOOD_POINTS_ADVICE)
        advice.setWordWrap(True)
        right.addWidget(advice)
        self.point_list = QListWidget()
        self.point_list.setIconSize(QSize(90, 90))
        right.addWidget(self.point_list, 1)
        buttons = QHBoxLayout()
        self.new_button = QPushButton("New point")
        self.unclick_button = QPushButton("Remove click here")
        self.delete_button = QPushButton("Delete point")
        for button in (self.new_button, self.unclick_button, self.delete_button):
            buttons.addWidget(button)
        right.addLayout(buttons)
        self.status = QLabel()
        self.status.setWordWrap(True)
        right.addWidget(self.status)
        layout.addLayout(right, 1)
        self.camera_combo.currentIndexChanged.connect(self.show_camera)
        self.picker.clicked.connect(self.on_click)
        self.point_list.currentRowChanged.connect(lambda _row: self.update_markers())
        self.point_list.itemChanged.connect(self.floor_ticked)
        self.new_button.clicked.connect(self.new_point)
        self.unclick_button.clicked.connect(self.remove_click_here)
        self.delete_button.clicked.connect(self.delete_point)

    # ── state ──
    def labels(self) -> list[str]:
        seen = []
        for click in self.page.clicks:
            if click.point_label not in seen:
                seen.append(click.point_label)
        return seen + [label for label in self.page.empty_points if label not in seen]

    def current_label(self) -> str | None:
        item = self.point_list.currentItem()
        return item.data(Qt.UserRole) if item is not None else None

    def current_camera(self) -> str | None:
        return self.camera_combo.currentText() or None

    def fill_cameras(self, camera_ids: list[str]) -> None:
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        self.camera_combo.addItems(camera_ids)
        self.camera_combo.blockSignals(False)
        self.show_camera()

    # ── drawing ──
    def show_camera(self) -> None:
        camera_id = self.current_camera()
        if camera_id is None:
            self.picker.set_image(None)
            return
        prepared = self.page.frames.get(camera_id)
        self.picker.set_image(prepared.image_bgr, prepared.valid_mask)
        self.update_markers()

    def update_markers(self) -> None:
        camera_id, selected = self.current_camera(), self.current_label()
        if camera_id is None or self.page.frames is None:
            return
        markers = []
        for click in self.page.clicks:
            if click.camera_id == camera_id:
                u, v = self.page.frames.to_display(camera_id, click.pixel_full_res)
                markers.append((click.point_label, u, v, SELECTED_COLOUR if click.point_label == selected else DONE_COLOUR))
        for (label, guide_camera), pixel in self.guides.items():
            if guide_camera == camera_id:
                u, v = self.page.frames.to_display(camera_id, pixel)
                markers.append((f"{label}?", u, v, SELECTED_COLOUR if label == selected else GUIDE_COLOUR))
        self.picker.set_markers(markers)

    def refresh_list(self) -> None:
        selected = self.current_label()
        self.point_list.blockSignals(True)
        self.point_list.clear()
        by_label = RigAlignmentStep.clicks_by_label(self.page.clicks)
        for label in self.labels():
            seen = by_label.get(label, {})
            first = next((c for c in self.page.clicks if c.point_label == label), None)
            item = QListWidgetItem(f"{label}   {len(seen)} camera(s): {', '.join(sorted(seen)) or '-'}")
            if first is not None:
                item.setIcon(QIcon(self.page.reminder(first)))
            item.setData(Qt.UserRole, label)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if label in self.page.floor_labels else Qt.Unchecked)
            item.setToolTip("ticked = this point lies on the floor (used to level the rig)")
            self.point_list.addItem(item)
            if label == selected:
                self.point_list.setCurrentItem(item)
        self.point_list.blockSignals(False)
        per_camera = {c: sum(1 for k in self.page.clicks if k.camera_id == c) for c in self.page.camera_ids}
        few = [c for c, n in per_camera.items() if n < 6]
        self.status.setText(f"{len(self.labels())} points, {len(self.page.clicks)} clicks; per camera: "
                            + ", ".join(f"{c} {n}" for c, n in per_camera.items())
                            + (f"<br>⚠ fewer than 6 points in: {', '.join(few)}" if few else "")
                            + "<br>Tick the points that lie on the floor (3+, spread out).")
        self.update_markers()

    # ── actions ──
    def new_point(self) -> None:
        # never reuse a number a tape still names: the tape would silently point at the new spot
        named = self.labels() + [n for m in self.page.table_measurements() if m.kind == "points" for n in (m.first, m.second)]
        numbers = [int(label[1:]) for label in named if label[1:].isdigit()]
        label = f"P{max(numbers, default=0) + 1}"
        self.page.empty_points.append(label)
        self.refresh_list()
        self.select(label)

    def select(self, label: str) -> None:
        for row in range(self.point_list.count()):
            if self.point_list.item(row).data(Qt.UserRole) == label:
                self.point_list.setCurrentRow(row)
                return

    def on_click(self, u: float, v: float) -> None:
        camera_id = self.current_camera()
        prepared = self.page.frames.get(camera_id)
        column, row = int(np.floor(u)), int(np.floor(v))
        height, width = prepared.valid_mask.shape
        if not (0 <= column < width and 0 <= row < height):
            self.picker.set_message("✗ refused: outside the image")
            return
        if not prepared.valid_mask[row, column]:
            self.picker.set_message("✗ refused: masked pixel (clock, black band, base…)")
            return
        if self.current_label() is None:
            self.new_point()
        label = self.current_label()
        source = self.page.frames.to_source(camera_id, u, v)
        self.page.clicks[:] = [c for c in self.page.clicks if not (c.point_label == label and c.camera_id == camera_id)]
        self.page.clicks.append(PointClick(label, camera_id, source))
        if label in self.page.empty_points:
            self.page.empty_points.remove(label)
        self.picker.set_message(f"✓ {label} in {camera_id}: now click it in the other cameras that see it")
        self.page.clicks_changed()

    def remove_click_here(self) -> None:
        label, camera_id = self.current_label(), self.current_camera()
        self.page.clicks[:] = [c for c in self.page.clicks if not (c.point_label == label and c.camera_id == camera_id)]
        self.page.clicks_changed()

    def delete_point(self) -> None:
        label = self.current_label()
        if label is None:
            return
        self.page.clicks[:] = [c for c in self.page.clicks if c.point_label != label]
        self.page.empty_points[:] = [p for p in self.page.empty_points if p != label]
        self.page.floor_labels[:] = [p for p in self.page.floor_labels if p != label]
        self.page.clicks_changed()

    def floor_ticked(self, item: QListWidgetItem) -> None:
        label = item.data(Qt.UserRole)
        on_floor = item.checkState() == Qt.Checked
        self.page.floor_labels[:] = [p for p in self.page.floor_labels if p != label] + ([label] if on_floor else [])
        self.page.clicks_changed(guides=False)


class AlignmentPage(QWidget):
    def __init__(self, window: "PoseCalibrationWindow"):
        super().__init__()
        self.window = window
        self.alignment: RigAlignmentStep | None = None
        self.frames: PreparedFrames | None = None
        self.clicks: list[PointClick] = []
        self.empty_points: list[str] = []          # created with "New point", no click yet
        self.floor_labels: list[str] = []
        self.camera_ids: list[str] = []
        self.solved_clicks: list[PointClick] | None = None
        layout = QVBoxLayout(self)
        self.info = QLabel()
        layout.addWidget(self.info)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self.points_tab = PointsTab(self)
        self.tabs.addTab(self.points_tab, "1  Points")
        self.tabs.addTab(self._build_measurements_tab(), "2  Tape measurements")
        self.tabs.addTab(self._build_solve_tab(), "3  Solve")
        self.tabs.addTab(self._build_floor_tab(), "4  Floor + origin")
        self.tabs.addTab(self._build_write_tab(), "5  Write rig.json")

    # ── building ──
    def _build_measurements_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel("Distances measured with the tape. <b>points</b>: two point labels (P1, P4…); <b>cameras</b>: "
                      "two camera ids. Role <b>fit</b> gives the metres (at least one: best a long Insta–Insta "
                      "distance); <b>check</b> is only compared afterwards (the honest test of the result: keep 2+, "
                      "one with an Ottica).")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.measurement_table = QTableWidget(0, 5)
        self.measurement_table.setHorizontalHeaderLabels(["kind", "first", "second", "metres", "role"])
        self.measurement_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.measurement_table, 1)
        row = QHBoxLayout()
        add, remove, save = QPushButton("Add"), QPushButton("Remove selected"), QPushButton("Save")
        for button in (add, remove, save):
            row.addWidget(button)
        layout.addLayout(row)
        self.tape_status = QLabel()
        self.tape_status.setWordWrap(True)
        layout.addWidget(self.tape_status)
        add.clicked.connect(lambda: self.add_measurement_row(TapeMeasurement("points", "", "", 1.0, "fit")))
        remove.clicked.connect(lambda: self.measurement_table.removeRow(self.measurement_table.currentRow()))
        save.clicked.connect(self.save_tapes)
        return tab

    def _build_solve_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.solve_button = QPushButton("▶  Solve: adjust every camera and point until the clicked rays meet")
        layout.addWidget(self.solve_button)
        self.solve_result = QPlainTextEdit()
        self.solve_result.setReadOnly(True)
        layout.addWidget(self.solve_result, 1)
        self.reset_focal_button = QPushButton("Use the lens-profile focal lengths again (then solve)")
        self.reset_focal_button.setEnabled(False)
        layout.addWidget(self.reset_focal_button)
        self.solve_button.clicked.connect(self.solve)
        self.reset_focal_button.clicked.connect(self.reset_focal_lengths)
        return tab

    def _build_floor_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.level_button = QPushButton("Level the rig with the points ticked 'on the floor' (tab 1)")
        layout.addWidget(self.level_button)
        layout.addWidget(QLabel("Origin camera (world x = its heading):"))
        self.origin_combo = QComboBox()
        layout.addWidget(self.origin_combo)
        self.floor_status = QLabel()
        self.floor_status.setWordWrap(True)
        layout.addWidget(self.floor_status)
        layout.addStretch(1)
        self.level_button.clicked.connect(self.level)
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
        self.clicks, self.floor_labels = self.alignment.load_clicks()
        self.empty_points, self.solved_clicks = [], None
        self.camera_ids = self.alignment.all_camera_ids()
        self.info.setText("Cameras: " + ", ".join(self.camera_ids))
        self.points_tab.fill_cameras(self.camera_ids)
        self.origin_combo.blockSignals(True)
        self.origin_combo.clear()
        plain = [c for c in self.alignment.reference.camera_ids if self.window.settings()[c].projection == "equirect"]
        self.origin_combo.addItems(plain)
        self.origin_combo.setCurrentText(self.alignment.origin_camera_id)
        self.origin_combo.blockSignals(False)
        self.measurement_table.setRowCount(0)
        for measurement in self.alignment.load_measurements():
            self.add_measurement_row(measurement)
        self.solve_result.setPlainText("")
        self.clicks_changed(save=False)

    def reminder(self, click) -> QPixmap:
        """A 160×160 crop around a click, with its cross."""
        prepared = self.frames.get(click.camera_id)
        u, v = self.frames.to_display(click.camera_id, click.pixel_full_res)
        image = cv2.copyMakeBorder(prepared.image_bgr, 80, 80, 80, 80, cv2.BORDER_CONSTANT)
        x, y = int(u) + 80, int(v) + 80
        crop = image[y - 80:y + 80, x - 80:x + 80].copy()
        cv2.drawMarker(crop, (80, 80), (0, 215, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(crop, click.point_label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)
        return _pixmap(crop, 90)

    def clicks_changed(self, save: bool = True, guides: bool = True) -> None:
        if save:
            self.alignment.save_clicks(self.clicks, self.floor_labels)
        if guides:
            try:
                self.points_tab.guides = self.alignment.guides(self.clicks)
            except (ValueError, np.linalg.LinAlgError):
                self.points_tab.guides = {}
        self.points_tab.refresh_list()

    # ── solve ──
    def solve(self) -> None:
        if not self.save_tapes():
            self.solve_result.setPlainText("✗ " + self.tape_status.text().lstrip("✗ ") + " (tab 2)")
            return
        measurements = self.table_measurements()
        clicks = list(self.clicks)

        def job(progress):
            return self.alignment.solve(clicks, measurements)

        def done(result):
            self.solved_clicks = clicks
            self.show_solve(result)
            self.clicks_changed(save=False)              # guides from the adjusted poses now
            if result.focal_suggestions and self.ask_focal(result.focal_suggestions):
                self.alignment.accept_focal_lengths({c: wanted for c, (_, wanted, _) in result.focal_suggestions.items()})
                self.alignment.save_clicks(self.clicks, self.floor_labels)
                self.solve()
        try:
            self.alignment.start_solution(clicks)
        except (ValueError, np.linalg.LinAlgError) as error:
            self.solve_result.setPlainText(f"✗ {error}")
            return
        self.window.run_job("alignment", job, done)

    def ask_focal(self, suggestions: dict[str, tuple[float, float, float]]) -> bool:
        lines = [f"{c}: {wanted:.0f} ± {sd:.0f} px instead of {used:.0f} px ({100 * (wanted / used - 1):+.0f} %)"
                 for c, (used, wanted, sd) in suggestions.items()]
        text = ("The clicks fit clearly better with other focal lengths:\n\n" + "\n".join(lines) +
                "\n\nThe lens profile may be off (e.g. the checkerboard didn't cover the image edges). Use these "
                "focal lengths and solve again? (The distortion stays from the profile; this can be undone.)")
        return QMessageBox.question(self, "Focal length", text) == QMessageBox.Yes

    def reset_focal_lengths(self) -> None:
        self.alignment.reset_focal_lengths()
        self.alignment.save_clicks(self.clicks, self.floor_labels)
        self.solve()

    def show_solve(self, result) -> None:
        lines = ["Camera            mismatch (px, rms)   uncertainty (± cm, ± °)"]
        for camera_id in self.camera_ids:
            lines.append(f"  {camera_id:<16} {result.mismatch_by_camera[camera_id]:8.2f}"
                         f"            ± {result.position_uncertainty_cm[camera_id]:.1f} cm, "
                         f"± {result.rotation_uncertainty_deg[camera_id]:.2f}°")
        lines.append(f"Estimated click precision: {result.noise_px:.2f} px (1 px assumed at least)")
        for camera_id, scale in self.alignment.focal_scale.items():
            lines.append(f"Focal length from the clicks in use: {camera_id} "
                         f"{self.alignment.intrinsics_of(camera_id)['fx']:.0f} px (lens profile × {scale:.3f})")
        self.reset_focal_button.setEnabled(bool(self.alignment.focal_scale))
        lines.append("Tape measurements (rig vs tape):")
        roles = {m.name: m.role for m in self.alignment.measurements}
        for name, value in result.deviation_by_measurement.items():
            line = f"  {name} ({roles.get(name, '?')}): {value:+.2f} %"
            if name in result.held_out_cm:
                line += f"   held out: {result.held_out_cm[name]:+.1f} cm"
            if name in result.tape_from_clicks:
                line += f"   (the clicks + other tapes say {result.tape_from_clicks[name]:.2f} m)"
            lines.append(line)
        if result.held_out_cm:
            rms = float(np.sqrt(np.mean(np.square(list(result.held_out_cm.values())))))
            lines.append(f"Honest tape error (each fit tape left out of the solve in turn): {rms:.1f} cm rms")
        lines.append({True: "✓ check measurements pass", False: "✗ a check measurement is off by more than 3 %",
                      None: "no check measurement"}[result.check_passed])
        worst = sorted(result.mismatch_by_click.items(), key=lambda item: -item[1])[:5]
        lines.append("Largest click mismatches: " + ", ".join(f"{l} in {c} {m:.1f} px" for (l, c), m in worst))
        lines += [f"⚠ {w}" for w in result.warnings]
        self.solve_result.setPlainText("\n".join(lines))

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

    def save_tapes(self) -> bool:
        """Saves the table unless a pair is measured twice (either order); says why."""
        measurements = self.table_measurements()
        problems = duplicate_tapes(measurements)
        if problems:
            self.tape_status.setText("✗ not saved: " + "; ".join(problems) + " (keep one, remove the other)")
            return False
        self.alignment.save_measurements(measurements)
        self.tape_status.setText(f"✓ saved {len(measurements)} tape measurement(s)")
        return True

    def table_measurements(self) -> list[TapeMeasurement]:
        measurements = []
        for row in range(self.measurement_table.rowCount()):
            first = self.measurement_table.item(row, 1).text().strip() if self.measurement_table.item(row, 1) else ""
            second = self.measurement_table.item(row, 2).text().strip() if self.measurement_table.item(row, 2) else ""
            measurements.append(TapeMeasurement(self.measurement_table.cellWidget(row, 0).currentText(), first, second,
                                                self.measurement_table.cellWidget(row, 3).value(),
                                                self.measurement_table.cellWidget(row, 4).currentText()))
        return measurements

    # ── floor ──
    def level(self) -> None:
        if self.alignment.bundle is None:
            self.floor_status.setText("Solve first (tab 3).")
            return
        plane, notes = self.alignment.level_from_floor_points(self.floor_labels, self.clicks)
        listing = "<br>".join(notes)
        if isinstance(plane, str):
            self.floor_status.setText(f"✗ {plane}<br>{listing}")
            return
        warnings = self.alignment.level_floor(plane)
        heights = ", ".join(f"{c} {plane.height_of(p[:3, 3]):.2f} m"
                            for c, p in self.alignment.bundle.camera_to_world.items())
        self.floor_status.setText(f"✓ floor set from {plane.inlier_count} point(s)<br>{listing}<br>Camera heights above it: {heights}"
                                  + ("<br>⚠ " + "<br>⚠ ".join(warnings) if warnings else ""))

    def choose_origin(self) -> None:
        if self.alignment is not None and self.origin_combo.currentText():
            self.alignment.choose_origin_camera(self.origin_combo.currentText())

    # ── rig ──
    def write_rig(self) -> None:
        if self.alignment.bundle is None or self.solved_clicks != self.clicks:
            self.write_result.setPlainText("✗ solve first: the clicks changed since the last solve (tab 3)")
            return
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
