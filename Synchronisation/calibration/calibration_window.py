"""
calibration_window.py – Operator window of the geometric calibration.

Layout
  top    : camera list (green = pattern seen, red = not seen, grey = no
           frame or unknown; panoramas have a view dropdown)
           | live preview of the selected camera/view with the detected board
           | capture panel (mode, Capture button, detection status, board size)
  bottom : intrinsic pictures | extrinsic captures | parameters,
           with the Calibrate Intrinsic and Calibrate Extrinsic buttons
"""

from __future__ import annotations

import threading

import cv2
from PyQt5.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QButtonGroup, QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QFrame,
    QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox,
    QPlainTextEdit, QPushButton, QRadioButton, QSizePolicy, QSpinBox,
    QSplitter, QVBoxLayout, QWidget,
)

from .parameter_engine import MIN_INTRINSIC_PICTURES, ParameterFindingEngine
from .pattern import PatternSpec
from .views import views_for

BACKGROUND = "#0d1117"
PANEL_BACKGROUND = "#161b22"
SELECTED_BACKGROUND = "#1f2a37"
BORDER = "#30363d"
TEXT = "#c9d1d9"
SECONDARY_TEXT = "#8b949e"
GREEN = "#3fb950"
RED = "#f85149"
GREY = "#484f58"
BLUE = "#58a6ff"


def button_style(background: str, hover: str) -> str:
    return (
        "QPushButton { background-color: " + background + "; color: white;"
        " border: none; border-radius: 4px; font-size: 11px;"
        " font-weight: bold; padding: 6px 12px; }"
        " QPushButton:hover { background-color: " + hover + "; }"
        " QPushButton:disabled { background-color: #444; color: #888; }"
    )


def format_position(position) -> str:
    x, y, z = position
    return f"({x:.3f}, {y:.3f}, {z:.3f}) m"


def format_pixels(value: float) -> str:
    return f"{value:.2f} px"


def format_plan(plan) -> str:
    """Text listing the cameras that will be calibrated and the skipped ones."""
    lines = ["Will be calibrated:"]
    if not plan.cameras_used:
        lines.append("  (none)")
    for camera_name, detail in plan.cameras_used:
        lines.append(f"  - {camera_name} ({detail})")
    if plan.cameras_skipped:
        lines.append("")
        lines.append("Skipped:")
        for camera_name, reason in plan.cameras_skipped:
            lines.append(f"  - {camera_name} ({reason})")
    return "\n".join(lines)


class WorkerResultSignal(QObject):
    """Qt widgets may only be touched from the Qt thread. A worker thread
    emits this signal with its result, and Qt delivers it in the Qt thread."""
    finished = pyqtSignal(object)


# ══════════════════════════════════════════════════════════════════════════════
#  Camera list entry
# ══════════════════════════════════════════════════════════════════════════════

class CameraItem(QFrame):
    clicked = pyqtSignal(str)          # camera id
    view_changed = pyqtSignal(str)     # camera id

    def __init__(self, camera_id: str, name: str, projection: str, parent=None):
        super().__init__(parent)
        self.camera_id = camera_id
        self.projection = projection
        self._detection_state = "unknown"
        self._selected = False
        self.setCursor(Qt.PointingHandCursor)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)

        name_label = QLabel(name)
        name_label.setStyleSheet(f"color: {TEXT}; font-weight: bold; border: none;")
        layout.addWidget(name_label)

        projection_label = QLabel(projection)
        projection_label.setStyleSheet(
            f"color: {SECONDARY_TEXT}; font-size: 9px; border: none;")
        layout.addWidget(projection_label)

        self.view_dropdown: QComboBox | None = None
        views = views_for(projection)
        if len(views) > 1:
            self.view_dropdown = QComboBox()
            self.view_dropdown.setStyleSheet(
                f"QComboBox {{ background: {BACKGROUND}; color: {TEXT};"
                f" border: 1px solid {BORDER}; padding: 2px; }}")
            for view in views:
                # the item text can change, the item data stays the view name
                self.view_dropdown.addItem(view.name, view.name)
            self.view_dropdown.currentIndexChanged.connect(self._on_view_selected)
            layout.addWidget(self.view_dropdown)
        self._update_style()

    @property
    def view_name(self) -> str:
        if self.view_dropdown is None:
            return "main"
        return self.view_dropdown.currentData()

    def _on_view_selected(self, _index):
        self.view_changed.emit(self.camera_id)

    def mousePressEvent(self, event):
        self.clicked.emit(self.camera_id)
        super().mousePressEvent(event)

    def set_selected(self, selected: bool):
        self._selected = selected
        self._update_style()

    def set_detection_state(self, state: str, view_states: dict[str, bool]):
        self._detection_state = state
        if self.view_dropdown is not None:
            for index in range(self.view_dropdown.count()):
                view_name = self.view_dropdown.itemData(index)
                text = view_name
                if view_states.get(view_name):
                    text = view_name + " (seen)"
                self.view_dropdown.setItemText(index, text)
        self._update_style()

    def _update_style(self):
        if self._detection_state == "found":
            border_color = GREEN
        elif self._detection_state == "not_found":
            border_color = RED
        else:
            border_color = GREY
        if self._selected:
            background = SELECTED_BACKGROUND
        else:
            background = PANEL_BACKGROUND
        self.setStyleSheet(
            f"CameraItem {{ background: {background};"
            f" border: 2px solid {border_color}; border-radius: 6px; }}")


# ══════════════════════════════════════════════════════════════════════════════
#  Window
# ══════════════════════════════════════════════════════════════════════════════

class CalibrationWindow(QDialog):

    def __init__(self, streams, projections: dict[str, str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Calibration")
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.resize(1400, 900)
        self.setStyleSheet(
            f"QDialog {{ background: {BACKGROUND}; }}"
            f" QLabel {{ color: {TEXT}; }}"
            f" QListWidget, QPlainTextEdit {{ background: {PANEL_BACKGROUND};"
            f" color: {TEXT}; border: 1px solid {BORDER}; }}"
            f" QRadioButton {{ color: {TEXT}; }}"
            f" QSpinBox, QDoubleSpinBox {{ background: {PANEL_BACKGROUND};"
            f" color: {TEXT}; border: 1px solid {BORDER}; padding: 2px; }}")

        self.engine = ParameterFindingEngine(streams, projections)
        self._camera_items: dict[str, CameraItem] = {}
        self._selected_camera_id: str | None = None
        self._busy = False
        self._pattern_in_preview = False

        self._worker_signal = WorkerResultSignal()
        self._worker_signal.finished.connect(self._on_work_finished)
        self._work_done_handler = None
        self._intrinsic_camera_id: str | None = None

        self._build_ui()
        if self.engine.cameras:
            self._select_camera(self.engine.cameras[0].camera_id)
        self._refresh_capture_lists()
        self._refresh_parameters_text()

        self.engine.start()
        self._preview_timer = QTimer(self)
        self._preview_timer.timeout.connect(self._refresh_preview)
        self._preview_timer.start(100)
        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self._refresh_camera_states)
        self._status_timer.start(500)

    # ── building the window ─────────────────────────────────────────────────

    def _build_ui(self):
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(10, 10, 10, 10)
        splitter = QSplitter(Qt.Vertical)
        root_layout.addWidget(splitter)

        top_part = QWidget()
        top_layout = QHBoxLayout(top_part)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.addWidget(self._build_camera_list())
        top_layout.addWidget(self._build_preview(), 1)
        top_layout.addWidget(self._build_capture_panel())
        splitter.addWidget(top_part)

        bottom_part = QWidget()
        bottom_layout = QHBoxLayout(bottom_part)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.addWidget(self._build_intrinsic_column(), 1)
        bottom_layout.addWidget(self._build_extrinsic_column(), 1)
        bottom_layout.addWidget(self._build_parameters_column(), 1)
        splitter.addWidget(bottom_part)

        splitter.setSizes([600, 300])

    def _section_title(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet(f"color: {SECONDARY_TEXT}; font-weight: bold;")
        return label

    def _build_camera_list(self) -> QWidget:
        layout = QVBoxLayout()
        layout.setSpacing(6)
        layout.addWidget(self._section_title("Cameras"))
        for camera in self.engine.cameras:
            camera_item = CameraItem(camera.camera_id, camera.name, camera.projection)
            camera_item.clicked.connect(self._select_camera)
            camera_item.view_changed.connect(self._select_camera)
            self._camera_items[camera.camera_id] = camera_item
            layout.addWidget(camera_item)
        if not self.engine.cameras:
            layout.addWidget(QLabel("No camera running"))
        layout.addStretch()

        container = QWidget()
        container.setLayout(layout)
        container.setFixedWidth(200)
        return container

    def _build_preview(self) -> QWidget:
        self.preview_label = QLabel("No frame")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(480, 360)
        self.preview_label.setSizePolicy(QSizePolicy.Expanding,
                                         QSizePolicy.Expanding)
        self.preview_label.setStyleSheet(
            f"background: #000; color: {SECONDARY_TEXT}; border: 1px solid {BORDER};")
        return self.preview_label

    def _build_capture_panel(self) -> QWidget:
        layout = QVBoxLayout()
        layout.setSpacing(10)

        layout.addWidget(self._section_title("Capture mode"))
        self.intrinsic_mode_button = QRadioButton("Intrinsic (selected camera)")
        self.extrinsic_mode_button = QRadioButton("Extrinsic (all cameras)")
        self.extrinsic_mode_button.setChecked(True)
        mode_buttons = QButtonGroup(self)
        mode_buttons.addButton(self.intrinsic_mode_button)
        mode_buttons.addButton(self.extrinsic_mode_button)
        mode_buttons.buttonClicked.connect(self._on_mode_changed)
        layout.addWidget(self.intrinsic_mode_button)
        layout.addWidget(self.extrinsic_mode_button)

        self.capture_button = QPushButton("Capture")
        self.capture_button.setMinimumHeight(48)
        self.capture_button.setStyleSheet(button_style("#238636", GREEN))
        self.capture_button.clicked.connect(self._on_capture_clicked)
        layout.addWidget(self.capture_button)

        self.detection_label = QLabel("")
        self.detection_label.setWordWrap(True)
        layout.addWidget(self.detection_label)

        help_label = QLabel(
            "Intrinsic: 10 or more pictures per perspective camera, with the "
            "board tilted and moved over the whole image.\n\n"
            "Extrinsic: keep the board still (on a wall) for all captures. "
            "Its first corner (red dot) is the origin.")
        help_label.setWordWrap(True)
        help_label.setStyleSheet(f"color: {SECONDARY_TEXT}; font-size: 10px;")
        layout.addWidget(help_label)
        layout.addStretch()

        self.cols_spinbox = QSpinBox()
        self.cols_spinbox.setRange(3, 40)
        self.cols_spinbox.setValue(self.engine.board.cols)
        self.rows_spinbox = QSpinBox()
        self.rows_spinbox.setRange(3, 40)
        self.rows_spinbox.setValue(self.engine.board.rows)
        self.square_spinbox = QDoubleSpinBox()
        self.square_spinbox.setRange(1, 1000)
        self.square_spinbox.setDecimals(1)
        self.square_spinbox.setSuffix(" mm")
        self.square_spinbox.setValue(self.engine.board.square_mm)
        self.cols_spinbox.valueChanged.connect(self._on_pattern_changed)
        self.rows_spinbox.valueChanged.connect(self._on_pattern_changed)
        self.square_spinbox.valueChanged.connect(self._on_pattern_changed)

        board_form = QFormLayout()
        board_form.addRow("Inner corners X", self.cols_spinbox)
        board_form.addRow("Inner corners Y", self.rows_spinbox)
        board_form.addRow("Square size", self.square_spinbox)
        layout.addLayout(board_form)

        container = QWidget()
        container.setLayout(layout)
        container.setFixedWidth(230)
        return container

    def _build_column(self, title: str, main_widget: QWidget,
                      bottom_widgets: list[QWidget]) -> QWidget:
        layout = QVBoxLayout()
        layout.addWidget(self._section_title(title))
        layout.addWidget(main_widget, 1)
        bottom_row = QHBoxLayout()
        for widget in bottom_widgets:
            bottom_row.addWidget(widget)
        layout.addLayout(bottom_row)
        container = QWidget()
        container.setLayout(layout)
        return container

    def _build_intrinsic_column(self) -> QWidget:
        self.intrinsic_list = QListWidget()
        self.intrinsic_list.setSelectionMode(QListWidget.ExtendedSelection)
        delete_button = QPushButton("Delete selected")
        delete_button.setStyleSheet(button_style("#555", "#666"))
        delete_button.clicked.connect(self._on_delete_intrinsic_clicked)
        self.calibrate_intrinsic_button = QPushButton("Calibrate Intrinsic")
        self.calibrate_intrinsic_button.setStyleSheet(button_style("#1f6feb", BLUE))
        self.calibrate_intrinsic_button.clicked.connect(self._on_calibrate_intrinsic_clicked)
        return self._build_column("Intrinsic pictures", self.intrinsic_list,
                                  [delete_button, self.calibrate_intrinsic_button])

    def _build_extrinsic_column(self) -> QWidget:
        self.extrinsic_list = QListWidget()
        self.extrinsic_list.setSelectionMode(QListWidget.ExtendedSelection)
        delete_button = QPushButton("Delete selected")
        delete_button.setStyleSheet(button_style("#555", "#666"))
        delete_button.clicked.connect(self._on_delete_extrinsic_clicked)
        self.calibrate_extrinsic_button = QPushButton("Calibrate Extrinsic")
        self.calibrate_extrinsic_button.setStyleSheet(button_style("#1f6feb", BLUE))
        self.calibrate_extrinsic_button.clicked.connect(self._on_calibrate_extrinsic_clicked)
        return self._build_column("Extrinsic captures", self.extrinsic_list,
                                  [delete_button, self.calibrate_extrinsic_button])

    def _build_parameters_column(self) -> QWidget:
        self.parameters_text = QPlainTextEdit()
        self.parameters_text.setReadOnly(True)
        self.parameters_text.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.parameters_text.setStyleSheet(
            f"background: {PANEL_BACKGROUND}; color: {TEXT};"
            f" font-family: 'Courier New'; font-size: 11px;")
        file_label = QLabel(str(self.engine.json_path))
        file_label.setStyleSheet(f"color: {SECONDARY_TEXT}; font-size: 9px;")
        file_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        return self._build_column("Parameters", self.parameters_text, [file_label])

    # ── selection ───────────────────────────────────────────────────────────

    def _select_camera(self, camera_id: str):
        self._selected_camera_id = camera_id
        for item_camera_id, camera_item in self._camera_items.items():
            camera_item.set_selected(item_camera_id == camera_id)
        view_name = self._camera_items[camera_id].view_name
        self.engine.set_selected(camera_id, view_name)
        self._pattern_in_preview = False
        self._update_buttons()

    def _on_mode_changed(self, _button):
        self._update_buttons()

    # ── timers ──────────────────────────────────────────────────────────────

    def _refresh_preview(self):
        if self._selected_camera_id is None:
            return
        view_name = self._camera_items[self._selected_camera_id].view_name
        image, pattern_found = self.engine.render_preview(
            self._selected_camera_id, view_name)
        self._pattern_in_preview = pattern_found

        if image is None:
            self.preview_label.setPixmap(QPixmap())
            self.preview_label.setText("No frame")
        else:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            height, width = rgb_image.shape[:2]
            bytes_per_line = 3 * width
            qt_image = QImage(rgb_image.data, width, height, bytes_per_line,
                              QImage.Format_RGB888).copy()
            pixmap = QPixmap.fromImage(qt_image)
            pixmap = pixmap.scaled(self.preview_label.size(), Qt.KeepAspectRatio,
                                   Qt.SmoothTransformation)
            self.preview_label.setPixmap(pixmap)
        self._update_buttons()

    def _refresh_camera_states(self):
        for camera_id, camera_item in self._camera_items.items():
            state = self.engine.camera_detection_state(camera_id)
            view_states = self.engine.view_detection_states(camera_id)
            camera_item.set_detection_state(state, view_states)

    def _update_buttons(self):
        camera = None
        if self._selected_camera_id is not None:
            camera = self.engine.camera(self._selected_camera_id)
        intrinsic_mode = self.intrinsic_mode_button.isChecked()

        can_capture = camera is not None and self._pattern_in_preview and not self._busy
        if camera is not None and intrinsic_mode and camera.is_panorama:
            can_capture = False
            message = "Panoramas need no intrinsic calibration"
            color = SECONDARY_TEXT
        elif self._busy:
            message = "Working..."
            color = SECONDARY_TEXT
        elif self._pattern_in_preview:
            message = "Pattern detected"
            color = GREEN
        else:
            message = "No pattern detected"
            color = RED
        if camera is not None and intrinsic_mode and not camera.is_panorama:
            count = self.engine.intrinsic_picture_count(camera.camera_id)
            message += f"\n{count} of {MIN_INTRINSIC_PICTURES} intrinsic pictures"
        self.capture_button.setEnabled(can_capture)
        self.detection_label.setText(message)
        self.detection_label.setStyleSheet(f"font-weight: bold; color: {color};")

        intrinsic_plan = self.engine.intrinsic_plan()
        extrinsic_plan = self.engine.extrinsic_plan()
        has_intrinsic_work = len(intrinsic_plan.cameras_used) > 0
        has_extrinsic_work = len(extrinsic_plan.cameras_used) > 0
        self.calibrate_intrinsic_button.setEnabled(has_intrinsic_work and not self._busy)
        self.calibrate_extrinsic_button.setEnabled(has_extrinsic_work and not self._busy)
        self.calibrate_intrinsic_button.setToolTip(format_plan(intrinsic_plan))
        self.calibrate_extrinsic_button.setToolTip(format_plan(extrinsic_plan))

        board_editable = self.engine.can_change_pattern() and not self._busy
        self.cols_spinbox.setEnabled(board_editable)
        self.rows_spinbox.setEnabled(board_editable)
        self.square_spinbox.setEnabled(board_editable)

    # ── running work in the background ──────────────────────────────────────

    def _run_in_background(self, work_function, done_handler):
        """Runs work_function in a thread, then done_handler(result) in the
        Qt thread. Only one job at a time (the buttons are disabled)."""
        self._busy = True
        self._work_done_handler = done_handler
        self._update_buttons()
        thread = threading.Thread(target=self._run_work, args=(work_function,),
                                  daemon=True, name="CalibWork")
        thread.start()

    def _run_work(self, work_function):
        try:
            result = work_function()
        except Exception as error:      # shown later in the Qt thread
            result = error
        self._worker_signal.finished.emit(result)

    def _on_work_finished(self, result):
        # An exception escaping a Qt slot closes the whole app (PyQt5),
        # so every error is caught here and shown in a dialog.
        try:
            self._busy = False
            self._refresh_capture_lists()
            self._update_buttons()
            if isinstance(result, Exception):
                raise result
            if self._work_done_handler is not None:
                self._work_done_handler(result)
        except Exception as error:
            QMessageBox.critical(self, "Calibration", "Error: " + repr(error))

    # ── capture ─────────────────────────────────────────────────────────────

    def _on_capture_clicked(self):
        if self.intrinsic_mode_button.isChecked():
            self._intrinsic_camera_id = self._selected_camera_id
            self._run_in_background(self._capture_intrinsic_picture,
                                    self._on_intrinsic_capture_done)
        else:
            self._run_in_background(self.engine.capture_extrinsic,
                                    self._on_extrinsic_capture_done)

    def _capture_intrinsic_picture(self):
        # runs in the worker thread
        return self.engine.capture_intrinsic(self._intrinsic_camera_id)

    def _on_intrinsic_capture_done(self, capture):
        if capture is None:
            QMessageBox.warning(self, "Capture",
                                "The pattern could not be detected precisely. "
                                "Try again.")

    def _on_extrinsic_capture_done(self, captures):
        if not captures:
            QMessageBox.warning(self, "Capture",
                                "No camera saw the pattern precisely.")

    def _refresh_capture_lists(self):
        self.intrinsic_list.clear()
        self.extrinsic_list.clear()

        captures_by_click = {}      # click id -> captures, in click order
        for capture in self.engine.captures:
            if capture.mode == "intrinsic":
                list_item = QListWidgetItem(capture.camera_name + "   " + capture.id)
                list_item.setData(Qt.UserRole, [capture.id])
                self.intrinsic_list.addItem(list_item)
            else:
                click_id = capture.click_id or capture.id
                if click_id not in captures_by_click:
                    captures_by_click[click_id] = []
                captures_by_click[click_id].append(capture)

        click_number = 0
        for click_id, captures in captures_by_click.items():
            click_number += 1
            camera_names = []
            capture_ids = []
            for capture in captures:
                name = capture.camera_name
                view_name = capture.detections[0].view
                if view_name != "main":
                    name = name + " (" + view_name + " view)"
                camera_names.append(name)
                capture_ids.append(capture.id)
            text = (f"Capture {click_number} - {click_id} - "
                    f"{len(captures)} camera(s): " + ", ".join(camera_names))
            list_item = QListWidgetItem(text)
            list_item.setData(Qt.UserRole, capture_ids)
            self.extrinsic_list.addItem(list_item)

    def _on_delete_intrinsic_clicked(self):
        self._delete_selected_items(self.intrinsic_list)

    def _on_delete_extrinsic_clicked(self):
        self._delete_selected_items(self.extrinsic_list)

    def _delete_selected_items(self, list_widget: QListWidget):
        selected_items = list_widget.selectedItems()
        if not selected_items:
            return
        question = f"Delete {len(selected_items)} item(s) and their pictures?"
        answer = QMessageBox.question(self, "Delete", question)
        if answer != QMessageBox.Yes:
            return
        for list_item in selected_items:
            for capture_id in list_item.data(Qt.UserRole):
                self.engine.delete_capture(capture_id)
        self._refresh_capture_lists()
        self._update_buttons()

    # ── board settings ──────────────────────────────────────────────────────

    def _on_pattern_changed(self, _value):
        board = PatternSpec(cols=self.cols_spinbox.value(),
                            rows=self.rows_spinbox.value(),
                            square_mm=self.square_spinbox.value())
        self.engine.set_pattern(board)
        self.engine.save()

    # ── calibration ─────────────────────────────────────────────────────────

    def _confirm(self, title: str, plan) -> bool:
        question = format_plan(plan) + "\n\nContinue?"
        answer = QMessageBox.question(self, title, question)
        return answer == QMessageBox.Yes

    def _on_calibrate_intrinsic_clicked(self):
        if not self._confirm("Calibrate Intrinsic", self.engine.intrinsic_plan()):
            return
        self._run_in_background(self.engine.calibrate_intrinsics,
                                self._on_intrinsic_calibration_done)

    def _on_calibrate_extrinsic_clicked(self):
        if not self._confirm("Calibrate Extrinsic", self.engine.extrinsic_plan()):
            return
        self._run_in_background(self.engine.calibrate_extrinsics,
                                self._on_extrinsic_calibration_done)

    def _camera_name(self, camera_id: str) -> str:
        camera = self.engine.camera(camera_id)
        if camera is None:
            return camera_id
        return camera.name

    def _on_intrinsic_calibration_done(self, results: dict):
        lines = []
        for camera_id, intrinsics in results.items():
            name = self._camera_name(camera_id)
            if "error" in intrinsics:
                lines.append(name + ": ERROR " + intrinsics["error"])
                continue
            focal_length = intrinsics["focal_length_px"][0]
            lines.append(f"{name}: focal length {focal_length:.1f} px, "
                         f"error {format_pixels(intrinsics['rms_error_px'])} "
                         f"({intrinsics['picture_count']} pictures)")
        self._show_results("Intrinsic results", lines)

    def _on_extrinsic_calibration_done(self, results: dict):
        lines = []
        for camera_id, extrinsics in results.items():
            name = self._camera_name(camera_id)
            if "error" in extrinsics:
                lines.append(name + ": ERROR " + extrinsics["error"])
                continue
            lines.append(f"{name}: position {format_position(extrinsics['camera_position_m'])}, "
                         f"error {format_pixels(extrinsics['rms_error_px'])}")
            if "warning" in extrinsics:
                lines.append("    Warning: " + extrinsics["warning"])
        self._show_results("Extrinsic results", lines)

    def _show_results(self, title: str, lines: list[str]):
        if not lines:
            lines = ["Nothing done."]
        QMessageBox.information(self, title, "\n".join(lines))
        self._refresh_parameters_text()

    def _refresh_parameters_text(self):
        lines = []
        for camera_id, camera_parameters in self.engine.parameters.items():
            name = camera_parameters.get("name", camera_id)
            projection = camera_parameters.get("projection", "")
            lines.append(f"{name} [{projection}]")

            intrinsics = camera_parameters.get("intrinsics")
            if intrinsics and "camera_matrix" in intrinsics:
                lines.extend(self._intrinsics_lines(intrinsics))

            extrinsics = camera_parameters.get("extrinsics")
            if extrinsics:
                lines.extend(self._extrinsics_lines(extrinsics))
            lines.append("")
        if not lines:
            lines = ["No parameters yet."]
        self.parameters_text.setPlainText("\n".join(lines))

    @staticmethod
    def _intrinsics_lines(intrinsics: dict) -> list[str]:
        camera_matrix = intrinsics["camera_matrix"]
        focal_x = camera_matrix[0][0]
        focal_y = camera_matrix[1][1]
        centre_x = camera_matrix[0][2]
        centre_y = camera_matrix[1][2]
        distortion_values = []
        for value in intrinsics["distortion_coefficients"]:
            distortion_values.append(f"{value:.4f}")
        distortion_text = ", ".join(distortion_values)
        lines = [f"  focal length = {focal_x:.1f}, {focal_y:.1f} px",
                 f"  principal point = {centre_x:.1f}, {centre_y:.1f} px",
                 f"  distortion = {distortion_text}"]
        if "rms_error_px" in intrinsics:
            lines.append(f"  error {format_pixels(intrinsics['rms_error_px'])}, "
                         f"{intrinsics.get('picture_count', '?')} pictures, "
                         f"{intrinsics.get('calibrated_at', '')}")
        return lines

    @staticmethod
    def _extrinsics_lines(extrinsics: dict) -> list[str]:
        distance = extrinsics["distance_to_board_m"]
        capture_count = len(extrinsics["capture_ids"])
        lines = [f"  position = {format_position(extrinsics['camera_position_m'])}",
                 f"  distance to board = {distance:.2f} m",
                 f"  error {format_pixels(extrinsics['rms_error_px'])}, "
                 f"{capture_count} capture(s), {extrinsics['calibrated_at']}"]
        if "warning" in extrinsics:
            lines.append("  Warning: " + extrinsics["warning"])
        return lines

    # ── closing ─────────────────────────────────────────────────────────────

    def reject(self):
        # The Esc key calls reject(), which only hides a dialog: close it
        # for real so the engine threads stop.
        self.close()

    def closeEvent(self, event):
        self._preview_timer.stop()
        self._status_timer.stop()
        self.engine.stop()
        super().closeEvent(event)
