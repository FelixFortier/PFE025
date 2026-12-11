"""
intrinsics_tool_window.py – the "Lens calibration" window (block 0). Qt only draws and
runs jobs; the logic is in checkerboard_calibrator.py and intrinsics_profile.py.

Opened by the separate app lens_calibration/lens_calibration_app.py. For each perspective camera (the Otticas):
  * Checkerboard tab: live view with the detected board, Capture after an optional
    countdown (big digits on the image + a beep, so whoever holds the board can get
    into position; press again to cancel), saved as PNG in
    lens_profiles/<camera_id>_captures/, reloaded next time), Add images…, Delete
    (moved to _deleted/, not erased), Solve;
  * Field of view / manual tab: a spec-sheet field of view, or typed values;
  * Save: lens_profiles/<camera_id>.json + the camera's "lens_profile" in config.json.
Board detection, capture and solving run in a background thread: the GUI never waits.
"""
from __future__ import annotations

import dataclasses
import math
import shutil
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                             QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit, QPushButton, QRadioButton,
                             QSpinBox, QTabWidget, QVBoxLayout, QWidget)

import config
from intrinsics.checkerboard_calibrator import CheckerboardIntrinsicsCalibrator
from intrinsics.checkerboard_pattern import PatternSpec, detect_fast, detect_precise, draw
from intrinsics.intrinsics_profile import (FOV_KINDS, PROFILE_FOLDER_NAME, CameraIntrinsicsProfile,
                                           check_intrinsics_profile, load_lens_profile, profile_from_field_of_view)
from shared.camera_settings import APP_FOLDER, CameraSettings
from shared.image_preparation import read_colour_image

LIVE_DETECTION_PERIOD_S = 0.3
DEFAULT_COUNTDOWN_S = 3
HOW_TO = ("Hold the board at different distances and TILT it (30–45°) left, right, up and down. "
          "Cover the whole image, especially the corners. Keep it still when you press Capture. "
          "15–25 pictures. Keep the camera's zoom and focus as they will be used.")


def save_lens_profile_in_config(camera_id: str, relative_path: str) -> None:
    """Sets the camera's "lens_profile" in config.json (the only config change this tool makes)."""
    configs = config.load_config_json()
    for camera in configs.get("cameras", []):
        if camera.get("id") == camera_id:
            camera["lens_profile"] = relative_path
    config.full_update_config_file(configs)


class IntrinsicsToolWindow(QWidget):
    def __init__(self, streams: dict, settings: dict[str, CameraSettings], parent: QWidget | None = None,
                 app_folder: Path = APP_FOLDER,
                 config_saver: Callable[[str, str], None] = save_lens_profile_in_config):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("Lens calibration (intrinsics)")
        self.resize(1400, 760)
        self.streams = streams
        self.settings = {cid: s for cid, s in settings.items() if s.projection == "perspective" and cid in streams}
        self.app_folder = Path(app_folder)
        self.config_saver = config_saver
        self.camera_id: str | None = None
        self.calibrator: CheckerboardIntrinsicsCalibrator | None = None
        self.profile: CameraIntrinsicsProfile | None = None       # computed, not yet saved
        self._executor = ThreadPoolExecutor(max_workers=1)          # capture, loading, solving
        self._live_executor = ThreadPoolExecutor(max_workers=1)     # live board detection
        self._live_job: Future | None = None
        self._job: Future | None = None
        self._job_done: Callable | None = None
        self._live_corners: np.ndarray | None = None
        self._last_live_detection = 0.0
        self._latest_frame: np.ndarray | None = None
        self._countdown_end: float | None = None       # monotonic time of the pending capture
        self._build_ui()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(120)
        if self.camera_list.count():
            self.camera_list.setCurrentRow(0)

    # ── UI ──────────────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        left.addWidget(QLabel("Perspective cameras"))
        self.camera_list = QListWidget()
        self.camera_list.setFixedWidth(230)
        for camera_id, s in self.settings.items():
            item = QListWidgetItem(self._camera_label(s))
            item.setData(Qt.UserRole, camera_id)
            self.camera_list.addItem(item)
        if not self.settings:
            left.addWidget(QLabel("No perspective camera is running."))
        self.camera_list.currentRowChanged.connect(self._on_camera_changed)
        left.addWidget(self.camera_list)
        root.addLayout(left)

        centre = QVBoxLayout()
        self.preview = QLabel("No frame")
        self.preview.setMinimumSize(800, 450)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setStyleSheet("background:#111; color:#888;")
        centre.addWidget(self.preview, 1)
        self.live_label = QLabel("")
        centre.addWidget(self.live_label)
        self.status = QLabel("")
        centre.addWidget(self.status)
        how_to = QLabel(HOW_TO)
        how_to.setWordWrap(True)
        how_to.setStyleSheet("color:#888;")
        centre.addWidget(how_to)
        buttons = QHBoxLayout()
        self.capture_button = QPushButton("◉  Capture")
        self.capture_button.clicked.connect(self._on_capture_clicked)
        self.countdown_spin = QSpinBox()
        self.countdown_spin.setRange(0, 60)
        self.countdown_spin.setValue(DEFAULT_COUNTDOWN_S)
        self.countdown_spin.setPrefix("Countdown ")
        self.countdown_spin.setSuffix(" s")
        self.countdown_spin.setToolTip("Seconds between pressing Capture and the picture (0 = immediately).")
        buttons.addWidget(self.countdown_spin)
        self.add_files_button = QPushButton("Add images…")
        self.add_files_button.clicked.connect(self._on_add_files)
        buttons.addWidget(self.capture_button)
        buttons.addWidget(self.add_files_button)
        centre.addLayout(buttons)
        root.addLayout(centre, 1)

        right = QVBoxLayout()
        self.tabs = QTabWidget()
        self.tabs.setFixedWidth(400)
        self.tabs.addTab(self._build_checkerboard_tab(), "Checkerboard")
        self.tabs.addTab(self._build_manual_tab(), "Field of view / manual")
        right.addWidget(self.tabs)
        form = QFormLayout()
        self.note_edit = QLineEdit()
        self.note_edit.setPlaceholderText("zoom / focus used, e.g. 'zoom 1x, focus fixed'")
        form.addRow("Note", self.note_edit)
        right.addLayout(form)
        self.results = QPlainTextEdit()
        self.results.setReadOnly(True)
        right.addWidget(self.results, 1)
        self.save_button = QPushButton("Save profile")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self._on_save)
        right.addWidget(self.save_button)
        root.addLayout(right)

    def _build_checkerboard_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        board = QGroupBox("Board (inner corners)")
        form = QFormLayout(board)
        default = PatternSpec()
        self.cols_spin = QSpinBox(); self.cols_spin.setRange(3, 30); self.cols_spin.setValue(default.cols)
        self.rows_spin = QSpinBox(); self.rows_spin.setRange(3, 30); self.rows_spin.setValue(default.rows)
        self.square_spin = QDoubleSpinBox(); self.square_spin.setRange(1, 1000); self.square_spin.setValue(default.square_mm)
        self.square_spin.setSuffix(" mm")
        form.addRow("Corners per row", self.cols_spin)
        form.addRow("Corners per column", self.rows_spin)
        form.addRow("Square size", self.square_spin)
        self.cols_spin.valueChanged.connect(self._on_board_changed)
        self.rows_spin.valueChanged.connect(self._on_board_changed)
        layout.addWidget(board)
        layout.addWidget(QLabel("Pictures"))
        self.picture_list = QListWidget()
        self.picture_list.setSelectionMode(QListWidget.ExtendedSelection)
        layout.addWidget(self.picture_list, 1)
        row = QHBoxLayout()
        self.delete_button = QPushButton("Delete selected")
        self.delete_button.clicked.connect(self._on_delete_pictures)
        self.solve_button = QPushButton("Solve")
        self.solve_button.clicked.connect(self._on_solve)
        row.addWidget(self.delete_button)
        row.addWidget(self.solve_button)
        layout.addLayout(row)
        self.advice_label = QLabel("")
        self.advice_label.setWordWrap(True)
        self.advice_label.setStyleSheet("color:#d29922;")
        layout.addWidget(self.advice_label)
        return tab

    def _build_manual_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.fov_radio = QRadioButton("From a field of view (spec sheet)")
        self.values_radio = QRadioButton("Typed values")
        self.fov_radio.setChecked(True)
        layout.addWidget(self.fov_radio)
        fov_form = QFormLayout()
        self.fov_spin = QDoubleSpinBox(); self.fov_spin.setRange(1, 179); self.fov_spin.setValue(90); self.fov_spin.setSuffix(" °")
        self.fov_kind = QComboBox(); self.fov_kind.addItems(FOV_KINDS)
        fov_form.addRow("Field of view", self.fov_spin)
        fov_form.addRow("Measured", self.fov_kind)
        layout.addLayout(fov_form)
        fov_hint = QLabel("Approximate (spec values are rounded), no distortion, valid only at the zoom the "
                          "field of view is given for. Check whether the spec is horizontal or diagonal.")
        fov_hint.setWordWrap(True)
        fov_hint.setStyleSheet("color:#888;")
        layout.addWidget(fov_hint)
        layout.addWidget(self.values_radio)
        values_form = QFormLayout()
        self.value_spins: dict[str, QDoubleSpinBox] = {}
        for name, low, high, decimals in [("fx", 1, 1e5, 2), ("fy", 1, 1e5, 2), ("cx", -1e4, 1e4, 2), ("cy", -1e4, 1e4, 2),
                                          ("k1", -10, 10, 5), ("k2", -10, 10, 5), ("p1", -1, 1, 6), ("p2", -1, 1, 6),
                                          ("k3", -10, 10, 5)]:
            spin = QDoubleSpinBox(); spin.setRange(low, high); spin.setDecimals(decimals)
            values_form.addRow(name, spin)
            self.value_spins[name] = spin
        layout.addLayout(values_form)
        hint = QLabel("cx, cy: pixel-centre convention (a centred principal point is W/2, H/2).")
        hint.setStyleSheet("color:#888;")
        layout.addWidget(hint)
        compute = QPushButton("Compute and check")
        compute.clicked.connect(self._on_compute_manual)
        layout.addWidget(compute)
        layout.addStretch(1)
        return tab

    # ── camera selection and pictures ──────────────────────────────────────

    def _camera_label(self, s: CameraSettings) -> str:
        has_profile = s.lens_profile_path is not None and Path(s.lens_profile_path).is_file()
        return f"{s.name}\n   profile: {'yes' if has_profile else 'none'}"

    def _captures_folder(self) -> Path:
        return self.app_folder / PROFILE_FOLDER_NAME / f"{self.camera_id}_captures"

    def _pattern(self) -> PatternSpec:
        return PatternSpec(self.cols_spin.value(), self.rows_spin.value(), self.square_spin.value())

    def _on_camera_changed(self, row: int):
        item = self.camera_list.item(row)
        if item is None:
            return
        self._cancel_countdown()
        self.camera_id = item.data(Qt.UserRole)
        self.profile = None
        self.save_button.setEnabled(False)
        self._live_corners = None
        settings = self.settings[self.camera_id]
        existing = load_lens_profile(settings)
        self.results.setPlainText(("Saved profile:\n" + _describe(existing, settings)) if existing
                                  else "No saved profile for this camera.")
        if existing is not None:
            self._fill_manual_values(existing)
        elif settings.resolution:
            self.value_spins["cx"].setValue(settings.resolution[0] / 2)
            self.value_spins["cy"].setValue(settings.resolution[1] / 2)
        self._reload_pictures()

    def _reload_pictures(self):
        """New calibrator for the current camera and board; re-detects the saved captures in the background."""
        self.calibrator = CheckerboardIntrinsicsCalibrator(self.settings[self.camera_id], self._pattern())
        self._refresh_picture_list()
        paths = sorted(self._captures_folder().glob("*.png"))
        if paths:
            pattern = self._pattern()
            self._start_job(lambda: [(p, _detect_file(p, pattern)) for p in paths], self._on_pictures_loaded,
                            f"loading {len(paths)} saved pictures…")

    def _on_pictures_loaded(self, results):
        not_found = []
        for path, detection in results:
            if detection is None:
                not_found.append(path.name)
            else:
                corners, size = detection
                self.calibrator.add_detected_corners(corners, size, path.stem, path)
        self._refresh_picture_list()
        self.status.setText(f"{len(results) - len(not_found)} saved pictures loaded"
                            + (f"; board not found in {len(not_found)} (other board size?)" if not_found else ""))

    def _on_board_changed(self):
        if self.camera_id:
            self._reload_pictures()

    def _refresh_picture_list(self):
        self.picture_list.clear()
        errors = self.profile.per_picture_rms_px if (self.profile and self.profile.source == "checkerboard") else {}
        for view in self.calibrator.views if self.calibrator else []:
            text = view.picture_id + (f"   {errors[view.picture_id]:.2f} px" if view.picture_id in errors else "")
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, view.picture_id)
            self.picture_list.addItem(item)
        advice = self.calibrator.advice() if self.calibrator else []
        self.advice_label.setText("\n".join(advice))

    def _on_capture_clicked(self):
        if self._countdown_end is not None:            # pressed again during the countdown: cancel
            self._cancel_countdown("Countdown cancelled.")
            return
        if self.countdown_spin.value() == 0:
            self._on_capture()
            return
        self._countdown_end = time.monotonic() + self.countdown_spin.value()
        self.countdown_spin.setEnabled(False)
        self._update_countdown()

    def _cancel_countdown(self, message: str = ""):
        self._countdown_end = None
        self.countdown_spin.setEnabled(True)
        self.capture_button.setText("◉  Capture")
        if message:
            self.status.setText(message)

    def _seconds_left(self) -> int | None:
        if self._countdown_end is None:
            return None
        return max(0, math.ceil(self._countdown_end - time.monotonic()))

    def _update_countdown(self):
        """Called every tick: shows the seconds left, and captures when they reach 0."""
        seconds_left = self._seconds_left()
        if seconds_left is None:
            return
        if seconds_left > 0:
            self.capture_button.setText(f"✕  Cancel ({seconds_left})")
            self.status.setText(f"Picture in {seconds_left} s… hold the board still")
            return
        self._cancel_countdown()
        QApplication.beep()
        self._on_capture()

    def _on_capture(self):
        if self._latest_frame is None or self.camera_id is None:
            self.status.setText("No frame to capture.")
            return
        frame, pattern = self._latest_frame.copy(), self._pattern()
        self._start_job(lambda: (frame, detect_precise(frame, pattern)), self._on_captured, "detecting the board…")

    def _on_captured(self, result):
        frame, corners = result
        if corners is None:
            self.status.setText("Board not found in that picture: not kept (hold it still, whole board visible).")
            return
        folder = self._captures_folder()
        folder.mkdir(parents=True, exist_ok=True)
        picture_id = time.strftime("%Y%m%d_%H%M%S")
        path = folder / f"{picture_id}.png"
        cv2.imencode(".png", frame)[1].tofile(str(path))
        self.calibrator.add_detected_corners(corners.reshape(-1, 2), (frame.shape[1], frame.shape[0]), picture_id, path)
        self._refresh_picture_list()
        self.status.setText(f"Picture {picture_id} kept ({len(self.calibrator.views)} in total).")

    def _on_add_files(self):
        if self.camera_id is None:
            return
        files, _ = QFileDialog.getOpenFileNames(self, "Pictures of the board", str(self.app_folder),
                                                "Images (*.png *.jpg *.jpeg *.bmp)")
        if not files:
            return
        pattern = self._pattern()
        paths = [Path(f) for f in files]
        self._start_job(lambda: [(p, _detect_file(p, pattern)) for p in paths], self._on_files_detected,
                        f"detecting the board in {len(paths)} images…")

    def _on_files_detected(self, results):
        folder = self._captures_folder()
        folder.mkdir(parents=True, exist_ok=True)
        added = 0
        for path, detection in results:
            if detection is None:
                continue
            copy = folder / path.name if not (folder / path.name).exists() else folder / f"{time.strftime('%H%M%S')}_{path.name}"
            if path.resolve().parent != folder.resolve():
                shutil.copy2(path, copy)
            else:
                copy = path
            corners, size = detection
            self.calibrator.add_detected_corners(corners, size, copy.stem, copy)
            added += 1
        self._refresh_picture_list()
        self.status.setText(f"{added} of {len(results)} images added (board not found in the others).")

    def _on_delete_pictures(self):
        deleted_folder = self._captures_folder() / "_deleted"
        for item in self.picture_list.selectedItems():
            view = self.calibrator.remove_view(item.data(Qt.UserRole))
            if view and view.image_path and Path(view.image_path).is_file():
                deleted_folder.mkdir(parents=True, exist_ok=True)
                shutil.move(str(view.image_path), str(deleted_folder / Path(view.image_path).name))
        self._refresh_picture_list()

    # ── solving and saving ──────────────────────────────────────────────────

    def _on_solve(self):
        if not self.calibrator or len(self.calibrator.views) < 3:
            self.status.setText("Capture at least 3 pictures first (10 or more for a good result).")
            return
        note = self.note_edit.text()
        self._start_job(lambda: self.calibrator.solve(note=note), self._on_solved, "solving…")

    def _on_solved(self, result):
        profile, _ = result
        self._show_profile(profile)
        self._refresh_picture_list()

    def _on_compute_manual(self):
        if self.camera_id is None:
            return
        settings = self.settings[self.camera_id]
        resolution = self._current_resolution()
        if resolution is None:
            self.results.setPlainText("Unknown resolution: no frame yet and no 'resolution' in the config.")
            return
        if self.fov_radio.isChecked():
            profile = profile_from_field_of_view(settings.camera_id, resolution, self.fov_spin.value(),
                                                 self.fov_kind.currentText(), self.note_edit.text())
        else:
            v = {name: spin.value() for name, spin in self.value_spins.items()}
            profile = CameraIntrinsicsProfile(settings.camera_id, resolution, v["fx"], v["fy"], v["cx"], v["cy"],
                                              [v["k1"], v["k2"], v["p1"], v["p2"], v["k3"]], "manual",
                                              note=self.note_edit.text())
        self._show_profile(profile)

    def _show_profile(self, profile: CameraIntrinsicsProfile):
        self.profile = profile
        self.results.setPlainText("New profile (not saved yet):\n" + _describe(profile, self.settings[self.camera_id]))
        self.save_button.setEnabled(True)

    def _on_save(self):
        if self.profile is None or self.camera_id is None:
            return
        self.profile.note = self.note_edit.text() or self.profile.note
        relative_path = f"{PROFILE_FOLDER_NAME}/{self.camera_id}.json"
        path = self.app_folder / relative_path
        self.profile.save(path)
        self.config_saver(self.camera_id, relative_path)
        self.settings[self.camera_id] = dataclasses.replace(self.settings[self.camera_id], lens_profile_path=path)
        self.camera_list.currentItem().setText(self._camera_label(self.settings[self.camera_id]))
        self.save_button.setEnabled(False)
        self.status.setText(f"Saved {relative_path} and set it in config.json. Restart the main app so it reads it; "
                            "older pose-calibration sessions will warn that the camera settings changed.")

    def _fill_manual_values(self, profile: CameraIntrinsicsProfile):
        for name, value in zip(("fx", "fy", "cx", "cy"), (profile.fx, profile.fy, profile.cx, profile.cy)):
            self.value_spins[name].setValue(value)
        for name, value in zip(("k1", "k2", "p1", "p2", "k3"), profile.distortion_array()):
            self.value_spins[name].setValue(float(value))
        self.note_edit.setText(profile.note)

    def _current_resolution(self) -> tuple[int, int] | None:
        if self._latest_frame is not None:
            return (self._latest_frame.shape[1], self._latest_frame.shape[0])
        resolution = self.settings[self.camera_id].resolution
        return tuple(resolution) if resolution else None

    # ── background jobs and the live view ───────────────────────────────────

    def _start_job(self, work: Callable, on_done: Callable, message: str) -> bool:
        if self._job is not None and not self._job.done():
            self.status.setText("Busy, try again in a moment.")
            return False
        self._job, self._job_done = self._executor.submit(work), on_done
        self.status.setText(message)
        return True

    def _tick(self):
        if self._job is not None and self._job.done():
            job, on_done = self._job, self._job_done
            self._job = self._job_done = None
            if job is not None and on_done is not None:
                try:
                    on_done(job.result())
                except Exception as error:          # e.g. OpenCV could not solve
                    self.status.setText(f"Failed: {error}")
        self._update_countdown()
        if self.camera_id is None:
            return
        tf = self.streams[self.camera_id].latest_frame()
        if tf is None or tf.frame is None:
            return
        self._latest_frame = tf.frame
        if self._live_job is not None and self._live_job.done():
            try:
                self._live_corners = self._live_job.result()
            except Exception:
                self._live_corners = None
            self._live_job = None
            self.live_label.setText("● Board found: press Capture" if self._live_corners is not None
                                    else "○ Board not visible (whole board in view? right corner counts?)")
        now = time.monotonic()
        if self._live_job is None and now - self._last_live_detection > LIVE_DETECTION_PERIOD_S:
            self._last_live_detection = now
            frame, pattern = tf.frame.copy(), self._pattern()
            self._live_job = self._live_executor.submit(detect_fast, frame, pattern)
        self._draw_preview(tf.frame)

    def _draw_preview(self, frame: np.ndarray):
        image = frame.copy()
        if self.calibrator and self.calibrator.views:
            coverage = self.calibrator.coverage_map()
            rows, columns = coverage.shape
            height, width = image.shape[:2]
            tint = np.zeros_like(image)
            for r in range(rows):
                for c in range(columns):
                    if coverage[r, c]:
                        tint[r * height // rows:(r + 1) * height // rows,
                             c * width // columns:(c + 1) * width // columns] = (0, min(60 + 30 * coverage[r, c], 160), 0)
            image = cv2.addWeighted(image, 1.0, tint, 0.5, 0)
        if self._live_corners is not None:
            draw(image, self._pattern(), self._live_corners)
        seconds_left = self._seconds_left()
        if seconds_left:
            text = str(seconds_left)
            scale = image.shape[0] / 60          # digits ~ 1/3 of the image height: readable from across the room
            (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, int(scale * 3))
            origin = ((image.shape[1] - text_width) // 2, (image.shape[0] + text_height) // 2)
            cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), int(scale * 8), cv2.LINE_AA)
            cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 220, 255), int(scale * 3), cv2.LINE_AA)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        qimage = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format_RGB888)
        self.preview.setPixmap(QPixmap.fromImage(qimage.copy()).scaled(
            self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def closeEvent(self, event):
        self._timer.stop()
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._live_executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)


def _detect_file(path: Path, pattern: PatternSpec):
    try:
        image = read_colour_image(path)
    except ValueError:
        return None
    corners = detect_precise(image, pattern)
    return None if corners is None else (corners.reshape(-1, 2), (image.shape[1], image.shape[0]))


def _describe(profile: CameraIntrinsicsProfile, settings: CameraSettings) -> str:
    fov = profile.field_of_view_deg()
    lines = [f"source: {profile.source}   resolution: {profile.resolution[0]}x{profile.resolution[1]}",
             f"fx = {profile.fx:.2f}   fy = {profile.fy:.2f}",
             f"cx = {profile.cx:.2f}   cy = {profile.cy:.2f}  (centre = {profile.resolution[0] / 2:.1f}, "
             f"{profile.resolution[1] / 2:.1f})",
             "distortion k1 k2 p1 p2 k3 = " + "  ".join(f"{v:.4f}" for v in profile.distortion_array()),
             f"field of view: {fov['horizontal']:.1f}° horizontal, {fov['vertical']:.1f}° vertical, "
             f"{fov['diagonal']:.1f}° diagonal"]
    if profile.rms_px is not None:
        lines.append(f"reprojection error: {profile.rms_px:.3f} px over {profile.n_pictures} pictures")
    if profile.note:
        lines.append(f"note: {profile.note}")
    warnings = check_intrinsics_profile(profile, settings.resolution)
    lines.append("")
    lines += [f"⚠ {w}" for w in warnings] or ["✓ no warnings"]
    return "\n".join(lines)
