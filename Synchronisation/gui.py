"""
gui.py – Interface graphique PyQt5 pour la surveillance multi-caméras.

Design inspiré d'un thème GitHub Dark professionnel.

Architecture :
  - Thread Qt : rendu preview (QTimer 66 ms, ~15 fps) + métriques (500 ms).
  - Thread Python dédié (RecPushThread) : interroge l'aligner à ~30 fps
    et pousse les snapshots au RecordingWorker sans bloquer le thread Qt.
  - Thread RecordingWorker : encode JPEG via cv2.imencode + mux MKV PyAV.
  - Les timestamps affichés proviennent exclusivement des streams
    (NDI timecode ou RTCP SR), jamais recalculés ici.
  - Métriques de synchronisation calculées par SyncMetricsEngine.
  - Alignement temporel via StreamAligner.
"""

import collections
import datetime
import math
import os
import queue
import threading
import time
import traceback
from fractions import Fraction
from collections import deque
import pyqtgraph as pg

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap, QColor
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
    QApplication,
)
import pyqtgraph as pg
pg.setConfigOptions(exitCleanup=True)

import config
from settings_window import SettingsDialog
from gst_camera_stream import TimestampedFrame
from flash_calibrator import FlashCalibrator
from ntp_clock import NTPClock
from stream_aligner import AlignedSnapshot, StreamAligner
from sync_metrics import SyncMetricsEngine
from tmiv_saver import write_tmiv_metadata
from tmiv_saver import write_tmiv_metadata
from flash_calibrator import ROI
from ROIDialog import ROIDialog
from recording_files.recording_file_writer import RecordingFileWriter, RecordingRefusedError
from shared.camera_settings import load_camera_settings


# ══════════════════════════════════════════════════════════════════════════════
#  PALETTE
# ══════════════════════════════════════════════════════════════════════════════
_BG      = "#0d1117"
_BG2     = "#161b22"
_BG3     = "#1c2128"
_BORDER  = "#30363d"
_TEXT    = "#c9d1d9"
_TEXT2   = "#8b949e"
_GOLD    = "#f0c040"
_GREEN   = "#3fb950"
_ORANGE  = "#d29922"
_RED     = "#f85149"
_BLUE    = "#58a6ff"

_FONT_MONO = "Courier New"
_FONT_UI   = "Segoe UI"

# Seuils offset pour la coloration (ms)
_OFF_GOOD = 10.0   # < 10 ms  → vert
_OFF_WARN = 33.0   # < 33 ms  → orange  (1 frame @30fps)
                   # ≥ 33 ms  → rouge


# ══════════════════════════════════════════════════════════════════════════════
#  UTILITAIRES
# ══════════════════════════════════════════════════════════════════════════════

def _style(color: str, size: int = 10, bold: bool = False,
           mono: bool = False) -> str:
    family = _FONT_MONO if mono else _FONT_UI
    weight = "bold" if bold else "normal"
    return (f"color: {color}; font-size: {size}px; font-weight: {weight}; "
            f"font-family: '{family}'; border: none;")


def _lbl(text: str = "", size: int = 10, color: str = _TEXT,
         bold: bool = False, mono: bool = False) -> QLabel:
    lw = QLabel(text)
    lw.setStyleSheet(_style(color, size, bold, mono))
    return lw


def _offset_color(abs_ms: float) -> str:
    if abs_ms < _OFF_GOOD:
        return _GREEN
    if abs_ms < _OFF_WARN:
        return _ORANGE
    return _RED


def _skip_pixels_for_preview(frame: np.ndarray, target_w: int,
                             target_h: int) -> np.ndarray:
    """Keep every n-th pixel of a frame much bigger than its preview tile.

    An area resize of a full 4K frame took ~48 ms per camera on the GUI
    thread (measured with 5 cameras). The tile is a few hundred pixels wide,
    so we keep at least twice the tile size and let INTER_AREA do the rest.
    """
    h, w = frame.shape[:2]
    step = min(w // max(1, 2 * target_w), h // max(1, 2 * target_h))
    return frame[::step, ::step] if step > 1 else frame


def _cv_to_pixmap(frame: np.ndarray, target_w: int, target_h: int,
                  keep_ratio: bool = False) -> QPixmap:
    """Convertit une frame BGR en QPixmap.
    keep_ratio=True → letterbox (bords noirs), False → étirer."""
    frame = _skip_pixels_for_preview(frame, target_w, target_h)
    if keep_ratio:
        h, w = frame.shape[:2]
        scale = min(target_w / w, target_h / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        y0, x0 = (target_h - nh) // 2, (target_w - nw) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, target_w, target_h, target_w * 3, QImage.Format_RGB888)
    else:
        resized = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, target_w, target_h, target_w * 3, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


# ══════════════════════════════════════════════════════════════════════════════
#  METRIC CARD
# ══════════════════════════════════════════════════════════════════════════════

class MetricCard(QFrame):
    """Petite carte affichant une valeur numérique avec titre et unité."""

    def __init__(self, title: str, unit: str, color: str = _GOLD, parent=None):
        super().__init__(parent)
        self._default_color = color
        self.setStyleSheet(f"QFrame {{ background-color: {_BG2}; "
                            f"border: 1px solid {_BORDER}; border-radius: 4px; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(1)

        t = _lbl(title, 9, _TEXT2)
        t.setAlignment(Qt.AlignCenter)
        lay.addWidget(t)

        self._val = _lbl("--", 20, color, bold=True, mono=True)
        self._val.setAlignment(Qt.AlignCenter)
        lay.addWidget(self._val)

        u = _lbl(unit, 8, _TEXT2)
        u.setAlignment(Qt.AlignCenter)
        lay.addWidget(u)

    def set_value(self, v: float, fmt: str = "{:.2f}", color: str | None = None):
        self._val.setText(fmt.format(v))
        c = color or self._default_color
        self._val.setStyleSheet(
            f"color: {c}; font-size: 20px; font-weight: bold; "
            f"font-family: '{_FONT_MONO}'; border: none;")


# ══════════════════════════════════════════════════════════════════════════════
#  CAMERA WIDGET
# ══════════════════════════════════════════════════════════════════════════════

class CameraWidget(QFrame):
    """
    Vignette d'une caméra :

      ┌────────────────────────────────────────────────────────┐
      │ ⬤  CAM 01  Ottica 4K #1              [NDI TC ✓]  12 TC│  ← top bar
      ├────────────────────────────────────────────────────────┤
      │                                                        │
      │                 vidéo (expanding)                      │
      │                                                        │
      ├────────────────────────────────────────────────────────┤
      │ 14:23:01.456  UTC              25.0 fps  |  seq 42     │  ← bottom bar
      └────────────────────────────────────────────────────────┘
    """

    _SRC_BADGE: dict[str, tuple[str, str]] = {
        "ndi_timecode": (f"background:{_GREEN};  color:#000;", "NDI TC \u2713"),
        "rtcp_sr":      (f"background:{_GREEN};  color:#000;", "RTCP SR \u2713"),
        "host_ntp":     (f"background:{_ORANGE}; color:#000;", "NTP host"),
    }
    _BADGE_COMMON = ("font-size:9px; font-weight:bold; border-radius:3px; "
                     "padding:1px 5px; border:none;")

    def __init__(self, cam_index: int, camera, parent=None):
        super().__init__(parent)
        self._camera = camera
        self._last_seq: int = -1
        self._last_frame_mono: float = 0.0
        self._keep_ratio = True

        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet(f"""
            QFrame {{
                background-color: {_BG2};
                border: 1px solid {_BORDER};
                border-radius: 4px;
            }}
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Top bar ───────────────────────────────────────────────────────
        top = QWidget()
        top.setFixedHeight(28)
        top.setStyleSheet(f"background-color:{_BG3}; border:none; "
                           f"border-bottom:1px solid {_BORDER};")
        tb = QHBoxLayout(top)
        tb.setContentsMargins(8, 0, 8, 0)
        tb.setSpacing(6)

        self._dot = _lbl("\u25cf", 9, _ORANGE)
        tb.addWidget(self._dot)
        tb.addWidget(_lbl(f"CAM {cam_index + 1:02d}", 11, _TEXT, bold=True))
        tb.addWidget(_lbl(camera.name, 10, _TEXT2))
        tb.addStretch()

        self._badge = QLabel("--")
        self._badge.setStyleSheet(
            f"color:{_TEXT2}; font-size:9px; border:none; padding:1px 5px;")
        tb.addWidget(self._badge)

        self._lbl_tc = _lbl("0 SR", 9, _TEXT2)
        tb.addWidget(self._lbl_tc)

        root.addWidget(top)

        # ── Video area ────────────────────────────────────────────────────
        self._video = QLabel("Waiting for stream\u2026")
        self._video.setAlignment(Qt.AlignCenter)
        self._video.setMinimumSize(260, 160)
        self._video.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._video.setStyleSheet(
            f"background:#000; color:{_TEXT2}; font-size:12px; border:none;")
        root.addWidget(self._video)

        # ── Bottom bar ────────────────────────────────────────────────────
        bot = QWidget()
        bot.setFixedHeight(32)
        bot.setStyleSheet(f"background-color:{_BG3}; border:none; "
                           f"border-top:1px solid {_BORDER};")
        bb = QHBoxLayout(bot)
        bb.setContentsMargins(8, 0, 8, 0)
        bb.setSpacing(0)

        self._btn_set_roi = QPushButton("\u26f6 Set ROI")
        #self._btn_set_roi.setFixedSize(140, 28)
        self._btn_set_roi.setStyleSheet(f"""
            QPushButton {{
                background-color: #238636; color: white;
                border: none; border-radius: 4px;
                font-size: 11px; font-weight: bold;
            }}
            QPushButton:hover   {{ background-color: {_BLUE}; }}
            QPushButton:pressed {{ background-color: #196127; }}
        """)
        self._btn_set_roi.clicked.connect(self._on_set_roi)
        tb.addWidget(self._btn_set_roi)

        
        self._lbl_utc = _lbl("UTC --:--:--.---", 13, _GOLD, bold=True, mono=True)
        bb.addWidget(self._lbl_utc)
        bb.addSpacing(8)
        self._lbl_age = _lbl("\u0394 --", 9, _TEXT2, mono=True)
        bb.addWidget(self._lbl_age)
        bb.addStretch()
        self._lbl_residual = _lbl("", 9, _TEXT2, mono=True)
        bb.addWidget(self._lbl_residual)
        bb.addSpacing(4)
        self._lbl_info = _lbl("-- fps  |  seq --", 9, _TEXT2, mono=True)
        bb.addWidget(self._lbl_info)

        root.addWidget(bot)

    def _on_set_roi(self):

        tf = self._camera.latest_frame()
        if tf is None:
            QMessageBox.warning(
                self,
                "ROI",
                "No frame available."
            )
            return

        roiFrame = tf.frame
        roiPixmap = _cv_to_pixmap(
            tf.frame,
            tf.frame.shape[1],  # full width
            tf.frame.shape[0],  # full height
            True
        )
        roid = ROIDialog(roiFrame, roiPixmap,self)

        if roid.exec_() == QDialog.Accepted:
            self._camera.roi = roid.roi()
            QMessageBox.warning(self, "ROI", f"X : {self._camera.roi.x}, Y : {self._camera.roi.y}, W : {self._camera.roi.width}, H : {self._camera.roi.height}")

    # ── Refresh ───────────────────────────────────────────────────────────

    def refresh(self, tf: TimestampedFrame | None = None,
                residual_ms: float | None = None):
        if tf is None:
            tf = self._camera.latest_frame()

        now_m = time.monotonic()

        if tf is not None:
            if tf.sequence_number != self._last_seq :
                vw, vh = self._video.width(), self._video.height()
                if vw > 0 and vh > 0:
                    self._video.setPixmap(_cv_to_pixmap(tf.frame, vw, vh, self._keep_ratio))

                utc = datetime.datetime.fromtimestamp(
                    tf.ntp_timestamp, tz=datetime.timezone.utc)
                self._lbl_utc.setText("UTC " + utc.strftime("%H:%M:%S.%f")[:-3])

                self._last_seq = tf.sequence_number
                self._last_frame_mono = now_m

                src = getattr(tf, "timestamp_source", "host_ntp")
                badge_css, badge_txt = self._SRC_BADGE.get(
                    src, (f"color:{_TEXT2};", src))
                self._badge.setText(badge_txt)
                self._badge.setStyleSheet(badge_css + self._BADGE_COMMON)
                
            if self._last_frame_mono > 0:
                age_ms = (now_m - self._last_frame_mono) * 1000
                age_color = (_GREEN if age_ms < 200
                             else _ORANGE if age_ms < 1000 else _RED)
                self._lbl_age.setText(f"\u0394 {age_ms:.0f}ms")
                self._lbl_age.setStyleSheet(_style(age_color, 9, mono=True))
            else:
                self._lbl_age.setText("\u0394 --")
                self._lbl_age.setStyleSheet(_style(_TEXT2, 9, mono=True))
        else:
            self._video.clear()
            self._video.setText("No signal")
            self._lbl_utc.setText("UTC --:--:--.---")
            self._badge.setText("--")
            self._badge.setStyleSheet(
                f"color:{_TEXT2}; font-size:9px; border:none;")
            self._lbl_age.setText("\u0394 --")
            self._lbl_age.setStyleSheet(_style(_TEXT2, 9, mono=True))

        # Résidu d'alignement.
        # Borné par l'intervalle inter-frames : ±8 ms @ 60 fps (Ottica),
        # ±18 ms @ 28 fps (Insta). Seuils ajustés en conséquence.
        if residual_ms is not None:
            res_color = (_GREEN if abs(residual_ms) < 25
                         else _ORANGE if abs(residual_ms) < 50 else _RED)
            self._lbl_residual.setText(f"\u00b1{abs(residual_ms):.1f}ms")
            self._lbl_residual.setStyleSheet(_style(res_color, 9, mono=True))
        else:
            self._lbl_residual.setText("")

        # FPS + séquence
        fps = self._camera.actual_fps
        seq = tf.sequence_number if tf is not None else 0
        self._lbl_info.setText(f"{fps:.1f} fps  |  seq {seq}")

        # Compteur timestamps caméra
        tc      = getattr(self._camera, "sr_count", 0)
        src_cam = getattr(self._camera, "timestamp_source", "host_ntp")
        tc_lbl  = "NDI" if src_cam == "ndi_timecode" else "SR"
        self._lbl_tc.setText(f"{tc} {tc_lbl}")
        self._lbl_tc.setStyleSheet(_style(_GREEN if tc > 0 else _TEXT2, 9))

        # Point de statut
        if self._camera.is_connected:
            self._dot.setStyleSheet(_style(_GREEN, 9))
        else:
            self._dot.setStyleSheet(_style(_RED, 9))
            if tf is None:
                self._video.setText("Reconnecting\u2026")


# ══════════════════════════════════════════════════════════════════════════════
#  RECORDING WORKER
# ══════════════════════════════════════════════════════════════════════════════

class RecordingWorker(threading.Thread):
    """Thread d'enregistrement découplé du GUI.

    Consomme des items `(AlignedSnapshot, aligner_enabled)` depuis une queue
    bornée (maxsize=8) et les passe au `RecordingFileWriter`, qui possède le
    format des fichiers (spec R1–R8 : fichiers nommés par camera_id,
    snapshots.csv, recording.json, frames répétées signalées).

    Architecture :
        StreamAligner → Queue(maxsize=8) → RecordingWorker → RecordingFileWriter
        GUI           → preview only (aucun enregistrement dans _refresh_video)

    NOTE: Les frames ne sont PAS copiées avant le push (voir
    `_push_snapshot_to_rec`) : aucune source ne réécrit une frame déjà bufferisée.

    NOTE: Les caméras Ottica tournent nativement à ~60fps, mais la timeline
    d'enregistrement est gouvernée par le StreamAligner (~28fps). ~50% des
    frames Ottica sont intentionnellement abandonnées (Option A).

    `dropped` est incrémenté par le GUI quand la queue est pleine.
    Après l'arrêt : `manifest` (RecordingManifest) ou `error` (texte).
    """

    def __init__(self, snapshot_queue: queue.Queue, writer: RecordingFileWriter):
        super().__init__(name="RecordingWorker", daemon=True)
        self._queue = snapshot_queue
        self.writer = writer
        self.dropped = 0          # snapshots droppés (queue pleine), compté par le GUI
        self.error: str = ""      # raison d'un arrêt anormal (montrée par le GUI)
        self.manifest = None      # RecordingManifest, rempli à la fermeture

    @property
    def written(self) -> int:
        """Snapshots écrits (toutes caméras simultanément)."""
        return self.writer.snapshot_count

    def run(self):
        try:
            while True:
                item = self._queue.get()
                if item is None:                      # sentinel → arrêt propre
                    break
                snapshot, aligner_enabled = item
                t_write_start = time.monotonic()
                self.writer.write_snapshot(snapshot, aligner_enabled, self.dropped)
                write_ms = (time.monotonic() - t_write_start) * 1000.0
                if write_ms > 100.0:
                    print(f"[RecordingWorker] Latence écriture élevée : {write_ms:.0f} ms", flush=True)
        except RecordingRefusedError as e:
            self.error = f"Recording refused: {e}"
            print(f"[RecordingWorker] {self.error}", flush=True)
        except Exception as e:
            self.error = f"Recording stopped by an error: {e!r}"
            print(f"[RecordingWorker] {self.error}", flush=True)
            traceback.print_exc()
        finally:
            try:
                self.manifest = self.writer.close(self.dropped)
            except Exception as e:
                self.error = self.error or f"Could not close the recording: {e!r}"
                print(f"[RecordingWorker] close: {e!r}", flush=True)
            print(f"[RecordingWorker] Done — {self.written} snapshots written, "
                  f"{self.dropped} dropped.", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN WINDOW
# ══════════════════════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):
    """Fenêtre principale de l'application."""

    def __init__(self, runtime):
        super().__init__()
        self.runtime = runtime

        self.setWindowTitle("Cam_Synchro")
        self.setMinimumSize(1280, 760)
        self.setStyleSheet(
            f"QMainWindow, QWidget {{ background-color:{_BG}; color:{_TEXT}; }}")

        # ── Recording state ───────────────────────────────────────────────
        self._recording: bool = False
        self._record_start_mono: float = 0.0
        self._record_dir: str = ""
        self._rec_queue:  queue.Queue | None = None
        self._rec_worker: RecordingWorker | None = None
        self._last_snap_ntp: float = 0.0  # déduplication côté producteur

        self._flash_calib = FlashCalibrator(self.runtime.streams)
        # Historique des calibrations idéales absolues (fenêtre glissante de 5).
        # Chaque entrée = {cam_id: ideal_calib_ms} — valeur absolue indépendante
        # de la calibration courante. Jamais remis à zéro entre les applications :
        # la médiane sur N mesures absorbe la variabilité pipeline ±75ms des Insta.
        self._flash_history: list[dict] = []
        self._flash_reject_streak: int = 0
        # True while a "Flash Check" runs: measure the visual spread with the
        # current delays and change nothing (the only metric that shows what
        # the eye sees; the NTP-based metrics can't, see sync_metrics.py).
        self._flash_measure_only: bool = False
        self._cam_name_by_id = {c.camera_id: c.name for c in self.runtime.streams}

        self._build_ui()
        self._start_timers()
        self._last_metrics_log = 0.0
        self.logged_delta_ms = 0.0
        self.logged_temp_res_ms = 0.0
        self._delta_samples = []

    # ── Construction UI ───────────────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Barre de titre ────────────────────────────────────────────────
        title_bar = QWidget()
        title_bar.setFixedHeight(40)
        title_bar.setStyleSheet(
            f"background-color:{_BG2}; border-bottom:1px solid {_BORDER};")
        tb = QHBoxLayout(title_bar)
        tb.setContentsMargins(14, 0, 14, 0)
        tb.setSpacing(12)

        logo = _lbl("\u25b6  CAM_SYNCHRO", 13, _TEXT, bold=True)
        logo.setStyleSheet(logo.styleSheet() + " letter-spacing:2px;")
        tb.addWidget(logo)
        tb.addStretch()

        self._btn_manage_streams = QPushButton("\u2699 Manage Streams")
        self._btn_manage_streams.setFixedSize(140, 28)
        self._btn_manage_streams.setStyleSheet(f"""
            QPushButton {{
                background-color: #238636; color: white;
                border: none; border-radius: 4px;
                font-size: 11px; font-weight: bold;
            }}
            QPushButton:hover   {{ background-color: {_BLUE}; }}
            QPushButton:pressed {{ background-color: #196127; }}
        """)
        self._btn_manage_streams.clicked.connect(self._on_manage_streams)
        tb.addWidget(self._btn_manage_streams)

        self._btn_align = QPushButton("\u27f3  Align streams")
        self._btn_align.setFixedSize(140, 28)
        self._btn_align.setStyleSheet(f"""
            QPushButton {{
                background-color: #238636; color: white;
                border: none; border-radius: 4px;
                font-size: 11px; font-weight: bold;
            }}
            QPushButton:hover   {{ background-color: {_GREEN}; }}
            QPushButton:pressed {{ background-color: #196127; }}
        """)
        self._btn_align.clicked.connect(self._on_align_toggle)
        tb.addWidget(self._btn_align)

        self._btn_flash = QPushButton("\u26a1  Flash Calib")
        self._btn_flash.setFixedSize(135, 28)
        self._btn_flash.setToolTip(
            "Measures the actual visual offset between the streams.\n"
            "Click, then trigger a sharp brightness change in the shared\n"
            "field of view (turn the light OFF or ON in a single action)\n"
            "during the capture window (8 s).")
        self._btn_flash.setStyleSheet(f"""
            QPushButton {{
                background-color: #a371f7; color: white;
                border: none; border-radius: 4px;
                font-size: 11px; font-weight: bold;
            }}
            QPushButton:hover   {{ background-color: #b389f9; }}
            QPushButton:pressed {{ background-color: #8957e5; }}
            QPushButton:disabled {{ background-color: #444; color: #888; }}
        """)
        self._btn_flash.clicked.connect(self._on_flash_calib)
        tb.addWidget(self._btn_flash)

        self._btn_flash_check = QPushButton("\u26a1  Flash Check")
        self._btn_flash_check.setFixedSize(125, 28)
        self._btn_flash_check.setToolTip(
            "Measures the visual offset between the streams WITHOUT changing\n"
            "any delay: use it after Flash Calib to see what is left.\n"
            "Same gesture: one sharp light OFF or ON during the capture window.")
        self._btn_flash_check.setStyleSheet(f"""
            QPushButton {{
                background-color: #6e5a9e; color: white;
                border: none; border-radius: 4px;
                font-size: 11px; font-weight: bold;
            }}
            QPushButton:hover   {{ background-color: #8570b8; }}
            QPushButton:pressed {{ background-color: #594985; }}
            QPushButton:disabled {{ background-color: #444; color: #888; }}
        """)
        self._btn_flash_check.clicked.connect(self._on_flash_check)
        tb.addWidget(self._btn_flash_check)

        self._btn_flash_reset = QPushButton("↺  Reset Calib")
        self._btn_flash_reset.setFixedSize(110, 28)
        self._btn_flash_reset.setToolTip(
            "Resets all flash calibration delays to 0 ms and clears the\n"
            "measurement history. Use this if the image alignment looks wrong\n"
            "after a bad calibration run.")
        self._btn_flash_reset.setStyleSheet(f"""
            QPushButton {{
                background-color: #555; color: #ccc;
                border: none; border-radius: 4px;
                font-size: 11px; font-weight: bold;
            }}
            QPushButton:hover   {{ background-color: #666; color: white; }}
            QPushButton:pressed {{ background-color: #444; color: white; }}
        """)
        self._btn_flash_reset.clicked.connect(self._on_flash_calib_reset)
        tb.addWidget(self._btn_flash_reset)

        self._btn_record = QPushButton("\u23fa  Record")
        self._btn_record.setFixedSize(120, 28)
        self._btn_record.setStyleSheet(f"""
            QPushButton {{
                background-color: {_RED}; color: white;
                border: none; border-radius: 4px;
                font-size: 11px; font-weight: bold;
            }}
            QPushButton:hover   {{ background-color: #da3633; }}
            QPushButton:pressed {{ background-color: #b62324; }}
        """)
        self._btn_record.clicked.connect(self._on_record_toggle)
        tb.addWidget(self._btn_record)

        # Pose calibration (blocks 1-3): its own window, using these live streams
        self._pose_calibration_window = None
        self._btn_pose_calibration = QPushButton("\u25ce  Pose calibration")
        self._btn_pose_calibration.setFixedSize(150, 28)
        self._btn_pose_calibration.setToolTip("Capture → Estimate → Alignment → rig.json (where every camera is in the room)")
        self._btn_pose_calibration.setStyleSheet(f"""
            QPushButton {{
                background-color: {_BG2}; color: {_TEXT};
                border: 1px solid {_BORDER}; border-radius: 4px;
                font-size: 11px; font-weight: bold;
            }}
            QPushButton:hover {{ border-color: {_BLUE}; }}
        """)
        self._btn_pose_calibration.clicked.connect(self._on_pose_calibration)
        tb.addWidget(self._btn_pose_calibration)

        self._lbl_rec_elapsed = _lbl("", 11, _RED, mono=True, bold=True)
        self._lbl_rec_elapsed.setVisible(False)
        tb.addWidget(self._lbl_rec_elapsed)

        root.addWidget(title_bar)

        # ── Métriques globales (au-dessus des flux) ──────────────────────
        cards_bar = QWidget()
        cards_bar.setFixedHeight(64)
        cards_bar.setStyleSheet(f"background-color:{_BG}; border:none;")
        cb = QHBoxLayout(cards_bar)
        cb.setContentsMargins(10, 4, 10, 4)
        cb.setSpacing(8)

        self._card_offset = MetricCard("MAX OFFSET", "ms",     _GOLD)
        self._card_jitter = MetricCard("AVG JITTER", "ms",     _GOLD)
        self._card_drift  = MetricCard("DRIFT",      "ms/min", _GREEN)
        for card in (self._card_offset, self._card_jitter, self._card_drift):
            cb.addWidget(card)

        root.addWidget(cards_bar)

        # ── Bandeau résultat validation (caché par défaut) ───────────────
        self._validation_bar = QFrame()
        self._validation_bar.setFixedHeight(48)
        self._validation_bar.setStyleSheet(
            f"QFrame {{ background-color: {_BG2}; "
            f"border: 1px solid {_BORDER}; border-radius: 4px; }}")
        self._validation_bar.setVisible(False)
        vb_lay = QHBoxLayout(self._validation_bar)
        vb_lay.setContentsMargins(14, 4, 14, 4)
        vb_lay.setSpacing(12)

        self._lbl_val_icon = _lbl("", 16, _GREEN, bold=True)
        vb_lay.addWidget(self._lbl_val_icon)
        self._lbl_val_title = _lbl("", 12, _TEXT, bold=True)
        vb_lay.addWidget(self._lbl_val_title)
        vb_lay.addSpacing(8)
        self._lbl_val_detail = _lbl("", 10, _TEXT2, mono=True)
        vb_lay.addWidget(self._lbl_val_detail)
        vb_lay.addStretch()
        self._lbl_val_spread = _lbl("", 14, _GOLD, bold=True, mono=True)
        vb_lay.addWidget(self._lbl_val_spread)

        root.addWidget(self._validation_bar)

        # ── Splitter vertical : vidéo en haut, graphe en bas ──────────
        splitter = QSplitter(Qt.Vertical)
        splitter.setStyleSheet(
            f"QSplitter::handle {{ background-color: {_BORDER}; height: 3px; }}")

        # ── Grille vidéo ─────────────────────────────────────────────────
        self.video_container = QWidget()
        n      = len(self.runtime.streams)
        nb_col = math.ceil(math.sqrt(n))

        self.grid = QGridLayout(self.video_container)
        self.grid.setContentsMargins(10, 4, 10, 4)
        self.grid.setSpacing(8)

        self._cam_widgets: dict[str, CameraWidget] = {}
        for idx, cam in enumerate(self.runtime.streams):
            cw = CameraWidget(idx, cam)
            self.grid.addWidget(cw, idx // nb_col, idx % nb_col)
            self._cam_widgets[cam.camera_id] = cw

        splitter.addWidget(self.video_container)

        # ── Graphiques : deux vues empilées ─────────────────────────────
        # 1) « Désync visuelle » : ce que l'œil voit à l'écran, calibration
        #    comprise (temps_visuel = ntp + display_delay + calib_delay).
        # 2) « Résidu temporel » : écart du timestamp affiché de chaque flux
        #    vs le temps de référence calculé par l'aligneur (ancien graphe).
        
        pg.setConfigOptions(antialias=True)

        
        _PLOT_COLORS = ["#58a6ff", "#3fb950", "#f85149",
                        "#bc8cff", "#ff7b72", "#79c0ff", "#56d364"]

        def _build_plot(title: str, ylabel: str):
            #Construit un PlotWidget configuré + ses courbes par caméra.
            w = pg.PlotWidget(title=title)
            w.setBackground(_BG2)
            w.showGrid(x=True, y=True, alpha=0.3)
            # Pas d'unité SI sur l'axe Y → pyqtgraph n'ajoute pas de préfixe
            # k/M (sinon les gros offsets bruts ≈ 20000 ms → "20 kms").
            w.setLabel("left", ylabel)
            w.getAxis("left").enableAutoSIPrefix(False)
            w.setLabel("bottom", "Elapsed time (s)")
            w.getAxis("bottom").enableAutoSIPrefix(False)
            w.addLegend(
                offset=(10, 10),
                labelTextColor='#ffffff',
                labelTextSize='10pt',
                pen=pg.mkPen('#555555'),
                brush=pg.mkBrush('#1c2128cc'),
                colCount=1)
            w.setMinimumHeight(140)

            # Bandes de tolérance (vert ±33 ms, jaune ±100 ms)
            vb = w.getPlotItem().getViewBox()
            green_band = pg.LinearRegionItem(
                values=(-33, 33), orientation='horizontal', movable=False,
                brush=pg.mkBrush(QColor(63, 185, 80, 40)),
                pen=pg.mkPen(None))
            green_band.setZValue(-10)
            vb.addItem(green_band)
            for vals in ((33, 100), (-100, -33)):
                band = pg.LinearRegionItem(
                    values=vals, orientation='horizontal', movable=False,
                    brush=pg.mkBrush(QColor(240, 192, 64, 30)),
                    pen=pg.mkPen(None))
                band.setZValue(-10)
                vb.addItem(band)

            # Ligne y=0 (référence)
            w.addItem(pg.InfiniteLine(
                angle=0, pos=0,
                pen=pg.mkPen('#888888', width=1, style=Qt.DashLine)))

            curves: dict[str, pg.PlotDataItem] = {}
            history: dict[str, collections.deque] = {}
            for i, cam in enumerate(self.runtime.streams[1:]):
                color = _PLOT_COLORS[i % len(_PLOT_COLORS)]
                curves[cam.camera_id] = w.plot(
                    pen=pg.mkPen(color, width=2),
                    name=f"{cam.name} − {self.runtime.streams[0].name}")
                history[cam.camera_id] = collections.deque(maxlen=300)
            return w, curves, history

        ref_name = self.runtime.streams[0].name
        # Graphe 1 : désync visuelle (effet réel perçu, calibration comprise)
        self._plot_widget, self._plot_curves, self._plot_history = _build_plot(
            f"Visual desync vs {ref_name}",
            "Visual desync (ms)")
        # Graphe 2 : résidu temporel vs temps de référence calculé
        (self._plot_widget_raw, self._plot_curves_raw,
         self._plot_history_raw) = _build_plot(
            f"Temporal residual vs {ref_name} (displayed timestamp vs target)",
            "Residual (ms)")

        self._plot_time_history: collections.deque = collections.deque(maxlen=300)
        self._plot_t0: float = 0.0

        # Fenêtre glissante du MAX OFFSET pour afficher une médiane lissée
        # au lieu du pic instantané. Le jitter RTCP des Insta produit des
        # pics ponctuels de ±150-340ms non représentatifs de la synchro
        # perçue ; la médiane sur ~15 s (30 ticks @ 2 Hz) reflète mieux
        # l'état réel sans masquer une vraie dérive.
        self._max_off_window: collections.deque = collections.deque(maxlen=30)

        # Marker vertical au moment où l'alignement est (dés)activé
        self._align_markers: list = []
        self._last_align_state: bool = self.runtime.aligner.is_enabled

        # Les deux graphes empilés verticalement dans un sous-splitter
        plots_splitter = QSplitter(Qt.Vertical)
        plots_splitter.addWidget(self._plot_widget)
        plots_splitter.addWidget(self._plot_widget_raw)
        plots_splitter.setStretchFactor(0, 1)
        plots_splitter.setStretchFactor(1, 1)

        splitter.addWidget(plots_splitter)
        splitter.setStretchFactor(0, 3)  # vidéo = 3/4
        splitter.setStretchFactor(1, 1)  # graphes = 1/4

        root.addWidget(splitter, stretch=1)
        
    # ── Timers ────────────────────────────────────────────────────────────────

    def _start_timers(self):
        # Timer rendu vidéo preview GUI : 15 fps suffisent à l'œil et libèrent
        # le thread GUI pour le timer d'enregistrement (qui doit, lui, tourner
        # à 30 fps pour produire des snapshots à pleine cadence).
        self._timer_video = QTimer(self)
        self._timer_video.timeout.connect(self._refresh_video)
        self._timer_video.start(66)       # ~15 fps affichage preview

        # Thread Python dédié à l'enregistrement (~30 fps), totalement
        # indépendant du thread Qt. Évite que le rendu GUI (resize+QImage,
        # ~40-60 ms) ne plafonne le rythme de capture d'enregistrement.
        self._rec_push_stop  = threading.Event()
        self._rec_push_thread = threading.Thread(
            target=self._rec_push_loop,
            name="RecPushThread",
            daemon=True,
        )
        self._rec_push_thread.start()

        self._timer_metrics = QTimer(self)
        self._timer_metrics.timeout.connect(self._refresh_metrics)
        self._timer_metrics.start(500)    # métriques 2 Hz

        # Timer dédié à la calibration flash : ~33 Hz, ne tourne que pendant
        # une session active. On le garde toujours "on" mais le tick() est
        # un no-op si la calibration n'est pas armée.
        self._timer_flash = QTimer(self)
        self._timer_flash.timeout.connect(self._refresh_flash_calib)
        self._timer_flash.start(100)  # 10 Hz suffit; évite de starve la GUI

        # Mise à jour de la durée d'enregistrement (1 Hz)
        self._timer_rec = QTimer(self)
        self._timer_rec.timeout.connect(self._refresh_rec_elapsed)
        self._timer_rec.start(1000)

    def _refresh_rec_elapsed(self):
        if not self._recording:
            return
        # Détection crash worker (depuis le thread Qt — accès widgets OK ici)
        if self._rec_worker is not None and not self._rec_worker.is_alive():
            rec_error = self._rec_worker.error or "the recording thread stopped"
            self._recording = False
            self._rec_worker = None
            self._rec_queue  = None
            self._lbl_rec_elapsed.setVisible(False)
            self._show_validation_message("\u2716", _RED, "Recording stopped", rec_error,
                                          f"Folder: {self._record_dir}", 20000)
            self._btn_record.setText("\u23fa  Record")
            self._btn_record.setStyleSheet(f"""
                QPushButton {{
                    background-color: {_RED}; color: white;
                    border: none; border-radius: 4px;
                    font-size: 11px; font-weight: bold;
                }}
                QPushButton:hover {{ background-color: #da3633; }}
                QPushButton:pressed {{ background-color: #b62324; }}
            """)
            self.setWindowTitle("Cam_Synchro")
            return
        elapsed = time.monotonic() - self._record_start_mono
        h = int(elapsed // 3600)
        m = int((elapsed % 3600) // 60)
        s = int(elapsed % 60)
        nframes = self._rec_worker.written if self._rec_worker else 0
        if self._rec_worker is not None and not self._rec_worker.writer.started:
            waiting = ", ".join(self._cam_name_by_id.get(cid, cid)
                                for cid in self._rec_worker.writer.waiting_for)
            self._lbl_rec_elapsed.setText(f"\u23fa  waiting for: {waiting}")
            return
        if h > 0:
            text = f"\u23fa  {h:d}:{m:02d}:{s:02d}  ({nframes} snapshots)"
        else:
            text = f"\u23fa  {m:02d}:{s:02d}  ({nframes} snapshots)"
        self._lbl_rec_elapsed.setText(text)

    # ── Slots ─────────────────────────────────────────────────────────────────

    def _note_aligner_state_for_recording(self, reason: str):
        """Enregistre offsets + délais courants dans recording.json (spec R5), si on enregistre."""
        if self._rec_worker is None:
            return
        delays_ms = {
            cam.camera_id: {
                "display": getattr(cam, "display_delay_sec", 0.0) * 1000.0,
                "calibration": getattr(cam, "calib_delay_sec", 0.0) * 1000.0,
                "dynamic": getattr(cam, "dynamic_delay_sec", 0.0) * 1000.0,
            }
            for cam in self.runtime.streams
        }
        self._rec_worker.writer.note_aligner_change(
            reason, self.runtime.aligner.is_enabled, self.runtime.aligner.get_offsets(), delays_ms)

    def _show_validation_message(self, icon: str, color: str, title: str,
                                 detail: str, extra: str, duration_ms: int):
        """Message temporaire dans la barre de validation."""
        try:
            self._lbl_val_icon.setText(icon)
            self._lbl_val_icon.setStyleSheet(_style(color, 16, bold=True))
            self._lbl_val_title.setText(title)
            self._lbl_val_detail.setText(detail)
            self._lbl_val_spread.setText(extra)
            self._validation_bar.setVisible(True)
            QTimer.singleShot(duration_ms, lambda: self._validation_bar.setVisible(False))
        except Exception:
            pass

    def _push_snapshot_to_rec(self, snapshot: AlignedSnapshot, aligner_enabled: bool):
        """Push le snapshot (sans copie des frames, voir plus bas) dans la queue d'enregistrement.

        Déduplication côté producteur : on ignore les snapshots dont le
        reference_ntp n'a pas changé (même instant logique).
        Drop oldest si la queue est pleine (backpressure explicite + log).
        """
        if self._rec_queue is None or not self._recording:
            return
        # Détection crash worker : si le thread est mort, on coupe le flux.
        # IMPORTANT : cette méthode est appelée depuis RecPushThread (non-Qt).
        # On ne touche PAS aux widgets Qt depuis ici — on se contente de
        # mettre _recording=False ; le prochain tick de _timer_rec (Qt thread)
        # détecte que le worker est mort et remet l'UI à jour.
        if self._rec_worker is not None and not self._rec_worker.is_alive():
            self._recording = False
            print("[CamSync] RecordingWorker died unexpectedly — recording stopped.", flush=True)
            self._rec_worker = None
            self._rec_queue  = None
            return
        if snapshot.reference_ntp <= self._last_snap_ntp:
            return
        self._last_snap_ntp = snapshot.reference_ntp

        # The snapshot goes into the queue as is, without copying its frames.
        # Copying 5 frames (~72 MB) took 48-52 ms per snapshot here, which
        # capped recording at ~19 snapshots/s (measured 2026-12-10). It is safe:
        #   - the aligner builds a new snapshot (new dicts) on every call;
        #   - no stream writes into a frame after buffering it: NDI and
        #     in-process RTP make a new array per frame, and separate-process
        #     frames are read-only views (a write would raise);
        #   - a separate-process frame stays valid until its shared-memory
        #     slot is reused, ~6 s after it arrived; this queue holds at most
        #     8 snapshots (~0.3 s at 30/s).
        if self._rec_queue.full():
            try:
                self._rec_queue.get_nowait()
                if self._rec_worker is not None:
                    self._rec_worker.dropped += 1
                    print(
                        f"[CamSync] Snapshot dropped (queue full) — "
                        f"total: {self._rec_worker.dropped}", flush=True)
            except queue.Empty:
                pass
        try:
            self._rec_queue.put_nowait((snapshot, aligner_enabled))
        except queue.Full:
            pass

    def _refresh_video(self):
        if self.runtime.aligner.is_enabled:
            snapshot = self.runtime.aligner.get_aligned_frames()
            for cam in self.runtime.streams:
                tf = snapshot.frames.get(cam.camera_id)
                self._cam_widgets[cam.camera_id].refresh(
                    tf,
                    residual_ms=snapshot.residuals_ms.get(cam.camera_id))
        else:
            for cam in self.runtime.streams:
                tf = cam.latest_frame()
                self._cam_widgets[cam.camera_id].refresh(tf)

    def _rec_push_loop(self):
        """Boucle d'enregistrement dans un thread Python dédié (~30 fps).

        Tourne en continu, indépendamment du thread Qt. Lorsque
        `self._recording` est True, interroge l'aligner et pousse les
        snapshots à la queue du worker.

        Toutes les opérations effectuées ici sont thread-safe :
          - `self.runtime.aligner.get_aligned_frames()` : lecture des buffers
            internes des caméras (locks internes).
          - `self._push_snapshot_to_rec()` : push dans une `queue.Queue`
            (thread-safe par construction) + lecture/écriture d'attributs
            simples (`_last_snap_ntp`, compteurs).
        AUCUN appel à des objets Qt depuis ce thread.
        """
        period = 0.033   # ~30 Hz
        while not self._rec_push_stop.is_set():
            t0 = time.monotonic()
            if self._recording:
                try:
                    aligner_enabled = self.runtime.aligner.is_enabled
                    snapshot = self.runtime.aligner.get_aligned_frames()
                    self._push_snapshot_to_rec(snapshot, aligner_enabled)
                except Exception as e:
                    print(f"[RecPushThread] Erreur : {e}", flush=True)
            # Sleep le reste de la période, en restant interruptible.
            elapsed = time.monotonic() - t0
            remaining = period - elapsed
            if remaining > 0:
                self._rec_push_stop.wait(remaining)

    def _refresh_metrics(self):
        # Un seul appel get_aligned_frames() par tick, réutilisé pour les
        # métriques, les cartes et le graphique.
        snap: AlignedSnapshot | None = None
        aligned_ts = None
        offsets = {}
        if self.runtime.aligner.is_enabled:
            snap = self.runtime.aligner.get_aligned_frames()
            offsets = self.runtime.aligner.get_offsets()
            aligned_ts = {}
            for cid, tf in snap.frames.items():
                if tf is not None:
                    # Timestamp corrigé = timestamp brut + offset correctif
                    aligned_ts[cid] = tf.ntp_timestamp + offsets.get(cid, 0.0)

        metrics = self.runtime.metrics_engine.compute_all_pairs(aligned_ts)

        if metrics:
            max_off    = max(abs(m.offset_ms)   for m in metrics)
            avg_jitter = (sum(m.jitter_ms        for m in metrics)
                          / len(metrics))
            avg_drift  = (sum(m.drift_ms_per_sec for m in metrics)
                          / len(metrics))
        else:
            max_off = avg_jitter = avg_drift = 0.0

        # MAX OFFSET affiché = médiane glissante du pic instantané. Absorbe
        # les pics ponctuels du jitter RTCP Insta pour donner une valeur
        # cohérente avec la synchro visuelle perçue (Flash Calib).
        self._max_off_window.append(max_off)
        max_off_display = float(np.median(self._max_off_window))

        drift_per_min = avg_drift * 60.0
        self._card_offset.set_value(max_off_display,
                                    color=_offset_color(max_off_display))
        self._card_jitter.set_value(avg_jitter,   color=_offset_color(avg_jitter))
        self._card_drift.set_value(drift_per_min, fmt="{:+.2f}")

        if self.runtime.aligner.check_drift_recalib(metrics):
            self._note_aligner_state_for_recording("drift recalibration")

        # ── Mise à jour graphique : désynchronisation visuelle réelle ────────
        # On trace le « temps visuel » de chaque frame affichée vs la référence :
        #   temps_visuel = ntp_frame + (display_delay + calib_delay)
        #   delta_ms     = (temps_visuel_cam - temps_visuel_ref) × 1000
        # Pourquoi ajouter la calibration ? En mode aligné, frame_at() choisit
        # volontairement des frames à des ntp décalés de -calib_delay (c'est la
        # latence pipeline qu'on compense EXPRÈS). Sans le +calib_delay le graphe
        # afficherait ce biais (≈ 340 ms pour les Insta) au lieu de la désync
        # résiduelle. Le +calib_delay annule ce biais → il ne reste que l'erreur
        # réelle (≈ 0 si bien synchro), cohérente avec le Visual spread du Flash
        # Calib. Mode OFF : latest_frame() applique déjà calib_delay en interne,
        # donc la même formule reste valable.
        ref_cam = self.runtime.streams[0]
        if self.runtime.aligner.is_enabled and snap is not None:
            ref_tf = snap.frames.get(ref_cam.camera_id)
        else:
            snap = None
            ref_tf = ref_cam.latest_frame()

        if ref_tf is not None:
            if self._plot_t0 == 0.0:
                self._plot_t0 = time.monotonic()
            t_sec = time.monotonic() - self._plot_t0

            ref_eff = (getattr(ref_cam, "display_delay_sec", 0.0)
                       + getattr(ref_cam, "calib_delay_sec", 0.0))
            ref_vis = (ref_tf.ntp_timestamp + ref_eff
                       + offsets.get(ref_cam.camera_id, 0.0))

            # Graphe 2 (résidu temporel) : suit l'évolution du timestamp
            # affiché de chaque flux par rapport au temps de référence calculé.
            #  - Mode ON  : residuals_ms[cam] = ntp_frame - target_ts, soit
            #    l'écart entre la frame retenue et la cible voulue par
            #    l'aligneur (≈ 0 si le buffer contient la bonne frame).
            #  - Mode OFF : pas de cible → écart des ntp_timestamp bruts des
            #    frames les plus récentes (réalité avant alignement).
            ref_residual = 0.0
            if self.runtime.aligner.is_enabled and snap is not None:
                ref_residual = snap.residuals_ms.get(ref_cam.camera_id, 0.0)

            

            for cam in self.runtime.streams[1:]:
                cid = cam.camera_id
                # ── Graphe 1 : désync visuelle (frame réellement affichée) ──
                if self.runtime.aligner.is_enabled and snap is not None:
                    cam_tf = snap.frames.get(cid)
                else:
                    cam_tf = cam.latest_frame()

                if cam_tf is not None:
                    cam_eff = (getattr(cam, "display_delay_sec", 0.0)
                               + getattr(cam, "calib_delay_sec", 0.0))
                    cam_vis = (cam_tf.ntp_timestamp + cam_eff
                               + offsets.get(cid, 0.0))
                    delta_ms = (cam_vis - ref_vis) * 1000.0
                    #self.logged_delta_ms = max(self.logged_delta_ms, abs(delta_ms)) # For logging
                    self._delta_samples.append(abs(delta_ms))
                    self._plot_history[cid].append(delta_ms)
                else:
                    if cid not in self._plot_history:
                        self._plot_history[cid] = deque(maxlen=300)
                    self._plot_history[cid].append(float("nan"))

                # ── Graphe 2 : résidu vs temps de référence calculé ─────────
                if self.runtime.aligner.is_enabled and snap is not None:
                    cam_residual = snap.residuals_ms.get(cid)
                    if cam_residual is not None:
                        self.logged_temp_res_ms = max(self.logged_temp_res_ms, abs(cam_residual - ref_residual)) # For logging
                        self._plot_history_raw[cid].append(cam_residual - ref_residual)
                    else:
                        self._plot_history_raw[cid].append(float("nan"))
                else:
                    cam_raw = cam.last_ntp_timestamp
                    ref_raw = ref_cam.last_ntp_timestamp
                    if cam_raw and ref_raw:
                        self.logged_temp_res_ms = max(self.logged_temp_res_ms, abs((cam_raw - ref_raw) * 1000.0)) # For logging
                        self._plot_history_raw[cid].append((cam_raw - ref_raw) * 1000.0)
                    else:
                        self._plot_history_raw[cid].append(float("nan"))

            self._plot_time_history.append(t_sec)

            now = time.monotonic()
            if now - self._last_metrics_log > 0.2:
                if self._delta_samples:
                    mean_delta = float(np.mean(self._delta_samples))
                    max_delta = float(np.max(self._delta_samples))
                else:
                    mean_delta = float("nan")
                    max_delta = float("nan")
                self.runtime.metrics_engine.log_summary(
                    max_offset_ms=max_off_display,
                    avg_jitter_ms=avg_jitter,
                    avg_drift_ms_per_sec=avg_drift,
                    visual_desync_ms=mean_delta,
                    max_residual_ms=self.logged_temp_res_ms,
                )

                self.logged_delta_ms = 0.0
                self.logged_temp_res_ms = 0.0
                self._delta_samples.clear()
                self._last_metrics_log = now

            # Marker vertical si l'état d'alignement a changé
            if self.runtime.aligner.is_enabled != self._last_align_state:
                color = '#3fb950' if self.runtime.aligner.is_enabled else '#f0c040'
                for w in (self._plot_widget, self._plot_widget_raw):
                    marker = pg.InfiniteLine(
                        angle=90, pos=t_sec,
                        pen=pg.mkPen(color, width=1, style=Qt.DotLine))
                    w.addItem(marker)
                    self._align_markers.append((t_sec, w, marker))
                self._last_align_state = self.runtime.aligner.is_enabled

            x = list(self._plot_time_history)
            for cid, curve in self._plot_curves.items():
                y = list(self._plot_history[cid])
                if len(x) == len(y):
                    curve.setData(x, y)
            for cid, curve in self._plot_curves_raw.items():
                y = list(self._plot_history_raw[cid])
                if len(x) == len(y):
                    curve.setData(x, y)

            # Purge markers hors de la fenêtre de 300 points
            if x:
                x_min = x[0]
                to_remove = [
                    (t, w, m) for (t, w, m) in self._align_markers if t < x_min]
                for t, w, m in to_remove:
                    w.removeItem(m)
                    self._align_markers.remove((t, w, m))

    # ── Flash calibration ────────────────────────────────────────────────────

    def _apply_flash_calibration(self, result) -> dict:
        """Applique la médiane des calibrations idéales absolues.

        Pour chaque flash on calcule la calibration IDÉALE ABSOLUE :
            ideal_i = existing_calib_i + (max_visual_off - visual_off_i)
                    = max_visual - capture_monotonic_i
        Cette valeur est indépendante de la calibration courante (c'est une
        propriété absolue du pipeline au moment du flash).

        On accumule ces idéales dans une fenêtre glissante (max 5) et on
        applique la MÉDIANE. Contrairement aux corrections incrémentales
        (qui s'accumulent et divergent quand le pipeline varie), la médiane
        converge vers l'offset pipeline moyen après 3-5 mesures.
        L'historique n'est PAS remis à zéro après application : les prochains
        flashs affineront la médiane sans perdre l'historique.
        """
        offs = result.relative_offsets_ms
        if not offs:
            return {}

        cam_by_id = {c.camera_id: c for c in self.runtime.streams}
        max_off = max(offs.values())

        # Calibration idéale absolue pour ce flash :
        #   ideal_i = existing_i + (max_off - off_i)  [équiv. à max_visual − capture_mono_i]
        ideal_this: dict[str, float] = {}
        for cid, off in offs.items():
            cam = cam_by_id.get(cid)
            if cam is None or not hasattr(cam, "set_calibration_delay"):
                continue
            existing_ms = getattr(cam, "calib_delay_sec", 0.0) * 1000.0
            ideal_this[cid] = max(0.0, existing_ms + (max_off - off))

        # ── Gardes de rejet : on ne pollue pas l'historique avec une mesure
        # manifestement fausse (flash mal détecté, RTCP pas encore stable,
        # ou skip-to-IDR qui a décalé les timestamps Insta d'un GOP entier).
        #
        # Règle 1 : spread > 150 ms à partir du 2e flash.
        #   Après la première calibration provisoire, le spread devrait être
        #   <150 ms si le pipeline est stable. Un spread > 150 ms signifie
        #   qu'un ou plusieurs timestamps sont erronés → on refuse la mesure.
        #
        # Règle 2 : outlier > 200 ms vs médiane courante (à partir du 3e flash).
        #   Si une caméra saute soudainement de ±200 ms par rapport à la
        #   médiane déjà calculée, c'est probablement un mauvais detect.
        _SPREAD_REJECT_MS  = 150.0   # règle 1 : spread trop grand
        _OUTLIER_REJECT_MS = 200.0   # règle 2 : écart vs médiane
        # Règle 0 (every flash, the first one too): pipelines differ by well under
        #   a second, so a larger spread is a wrong detection. Applied unchecked,
        #   one such first flash locked a camera 3.8 s back, and rule 1 then
        #   rejected every later flash.
        # Règle 3 (every flash): a camera can only be shown as far back as its
        #   frame buffer reaches (SYNC_BUFFER_SEC × TARGET_FPS frames: ~3 s at
        #   30 fps, ~1.5 s at 60 fps). A longer delay would just show its oldest
        #   frame (latest_frame) or no frame (aligned mode, frame_at), so the
        #   measurement is refused instead of applied.
        _PLAUSIBLE_SPREAD_MS = 1000.0
        _BUFFER_MARGIN_MS    = 200.0

        n_hist_before = len(self._flash_history)

        if result.spread_ms > _PLAUSIBLE_SPREAD_MS:
            reason = (f"spread {result.spread_ms:.0f}ms > {_PLAUSIBLE_SPREAD_MS:.0f}ms "
                      f"(not a real pipeline difference: a wrong detection)")
            print(f"[FlashCalib] Measurement REJECTED — {reason}", flush=True)
            return {"_rejected": True, "_reason": reason}

        too_long = []
        for cid, ideal_ms in ideal_this.items():
            cam = cam_by_id[cid]
            try:
                buf = cam.get_buffer_snapshot()
                reach_ms = (buf[-1].capture_monotonic - buf[0].capture_monotonic) * 1000.0 if len(buf) > 1 else 0.0
            except Exception:
                continue
            other_ms = (getattr(cam, "display_delay_sec", 0.0) + getattr(cam, "dynamic_delay_sec", 0.0)) * 1000.0
            if ideal_ms + other_ms > reach_ms - _BUFFER_MARGIN_MS:
                too_long.append(f"{self._cam_name_by_id.get(cid, cid)} needs {ideal_ms + other_ms:.0f}ms, "
                                f"its buffer holds {reach_ms:.0f}ms")
        if too_long:
            reason = "delay longer than the frame buffer: " + "; ".join(too_long)
            print(f"[FlashCalib] Measurement REJECTED — {reason}", flush=True)
            return {"_rejected": True, "_reason": reason}

        if n_hist_before >= 1 and result.spread_ms > _SPREAD_REJECT_MS:
            print(
                f"[FlashCalib] Measurement REJECTED — spread={result.spread_ms:.0f}ms "
                f"> {_SPREAD_REJECT_MS:.0f}ms — history and calibration unchanged.",
                flush=True,
            )
            return {"_rejected": True, "_reason": f"spread {result.spread_ms:.0f}ms > {_SPREAD_REJECT_MS:.0f}ms"}

        if n_hist_before >= 2:
            import statistics as _stat_tmp
            _running: dict[str, float] = {}
            _all_prev = set()
            for h in self._flash_history:
                _all_prev.update(h.keys())
            for _cid in _all_prev:
                _vals = sorted(h[_cid] for h in self._flash_history if _cid in h)
                if _vals:
                    _running[_cid] = _vals[len(_vals) // 2]
            _outliers = []
            for _cid, _new_val in ideal_this.items():
                _med = _running.get(_cid)
                if _med is not None and abs(_new_val - _med) > _OUTLIER_REJECT_MS:
                    _name = self._cam_name_by_id.get(_cid, _cid)
                    _outliers.append(
                        f"{_name}: new={_new_val:.0f}ms med={_med:.0f}ms "
                        f"Δ={abs(_new_val - _med):.0f}ms"
                    )
            if _outliers:
                print(
                    f"[FlashCalib] Measurement REJECTED — outlier(s): "
                    f"{', '.join(_outliers)} — history and calibration unchanged.",
                    flush=True,
                )
                return {"_rejected": True, "_reason": "outlier: " + "; ".join(_outliers)}

        # Fenêtre glissante de 5 idéales absolues (pas de clear après apply)
        self._flash_history.append(ideal_this)
        if len(self._flash_history) > 5:
            self._flash_history.pop(0)
        n_hist = len(self._flash_history)

        # Médiane par caméra + écart-type (indicateur de stabilité)
        all_cids = set()
        for h in self._flash_history:
            all_cids.update(h.keys())

        import statistics as _statistics
        median_ideal: dict[str, float] = {}
        per_cam_vals: dict[str, list] = {}
        stds: dict[str, float] = {}
        for cid in all_cids:
            vals = sorted(h[cid] for h in self._flash_history if cid in h)
            per_cam_vals[cid] = vals
            median_ideal[cid] = vals[len(vals) // 2]
            stds[cid] = _statistics.stdev(vals) if len(vals) >= 2 else 0.0

        if not median_ideal:
            return {}

        # σmax n'est significatif qu'avec ≥ 2 mesures (stdev(1 valeur) = 0 par convention
        # mais ne reflète pas la stabilité réelle du pipeline).
        max_std = max(stds.values()) if stds else 0.0
        if n_hist < 2:
            stability = f"1 measurement — run {5 - n_hist} more flash(s) to stabilize median"
        elif max_std < 40:
            stability = "✓ stable"
        elif max_std < 80:
            stability = "⚠ unstable"
        else:
            stability = "✗ very unstable"

        # Application de la médiane
        applied: dict[str, float] = {}
        for cid, ideal_ms in median_ideal.items():
            cam = cam_by_id.get(cid)
            if cam is None or not hasattr(cam, "set_calibration_delay"):
                continue
            cam.set_calibration_delay(max(0.0, ideal_ms) / 1000.0)
            applied[cid] = ideal_ms

        if n_hist >= 2:
            label = f"median {n_hist} measurement(s) · σmax={max_std:.0f}ms · {stability}"
        else:
            label = f"provisional (1 measurement) — {stability}"
        print(f"[FlashCalib] Calibration appliquée ({label}) :", flush=True)
        for cid, d in sorted(applied.items(), key=lambda x: -x[1]):
            name = self._cam_name_by_id.get(cid, cid)
            hist_str = ", ".join(f"{v:.0f}" for v in per_cam_vals.get(cid, []))
            print(f"  {name:25s} calib_delay = {d:6.0f} ms  "
                  f"(ideals: [{hist_str}])", flush=True)
        self._flash_reject_streak = 0
        return applied

    def _on_flash_calib_reset(self):
        """Remet tous les délais de calibration flash à 0 et vide l'historique."""
        self._flash_history.clear()
        self._flash_reject_streak = 0
        for cam in self.runtime.streams:
            if hasattr(cam, "set_calibration_delay"):
                cam.set_calibration_delay(0.0)
        self._note_aligner_state_for_recording("flash calibration reset")
        print("[FlashCalib] Calibration RESET — all calib_delay set to 0 ms, "
              "history cleared.", flush=True)
        self._lbl_val_icon.setText("↺")
        self._lbl_val_icon.setStyleSheet(_style("#888888", 16, bold=True))
        self._lbl_val_title.setText("Calibration reset — all delays set to 0 ms")
        self._lbl_val_detail.setText("Run Flash Calib again to recalibrate.")
        self._lbl_val_spread.setText("")
        self._validation_bar.setVisible(True)
        QTimer.singleShot(8000, lambda: self._validation_bar.setVisible(False))

    def _reset_flash_buttons(self):
        self._btn_flash.setText("\u26a1  Flash Calib")
        self._btn_flash_check.setText("\u26a1  Flash Check")

    def _on_flash_calib(self):
        """Flash Calib: measure the visual offset, then apply delays."""
        self._start_flash(measure_only=False)

    def _on_flash_check(self):
        """Flash Check: measure the visual offset only; no delay changes."""
        self._start_flash(measure_only=True)

    def _start_flash(self, measure_only: bool):
        """Démarre une session de mesure d'écart visuel par flash lumineux."""
        mode = "check" if measure_only else "calibration"
        print(f"[FlashCalib] Button clicked ({mode}).", flush=True)
        if self._flash_calib.is_running:
            print("[FlashCalib] Session in progress → cancel.", flush=True)
            self._flash_calib.cancel()
            self._reset_flash_buttons()
            self._validation_bar.setVisible(False)
            return
        self._flash_measure_only = measure_only

        # Avertir si le modèle RTCP n'est pas encore stabilisé sur une Insta.
        # La fenêtre glissante de 20 SRs (~100 s) doit être pleine pour que
        # la médiane RTCP converge ; avant cela, les timestamps Insta dérivent.
        _RTCP_MIN_SR = 20
        rtcp_warn = []
        roi_count = 0
        for _cam in self.runtime.streams:
            if hasattr(_cam, 'sr_count') and hasattr(_cam, 'name'):
                _sc = _cam.sr_count
                if 0 < _sc < _RTCP_MIN_SR:
                    rtcp_warn.append(f"{_cam.name}: {_sc}/{_RTCP_MIN_SR} SRs")
            if getattr(_cam, "roi", None) is not None:
                roi_count += 1
        if rtcp_warn:
            print(f"[FlashCalib] WARNING: RTCP not yet stable — "
                  f"{', '.join(rtcp_warn)} — wait ~{_RTCP_MIN_SR * 5}s",
                  flush=True)
            self._lbl_val_icon.setText("⚠")
            self._lbl_val_icon.setStyleSheet(_style(_GOLD, 16, bold=True))
            self._lbl_val_title.setText(
                "RTCP not yet stable — timestamps may be unreliable")
            self._lbl_val_detail.setText(", ".join(rtcp_warn))
            self._lbl_val_spread.setText("")
            self._validation_bar.setVisible(True)
            self._validation_bar.raise_()
            # On laisse quand même démarrer : l'utilisateur est prévenu.
        ok = self._flash_calib.start(mode=mode)
        print(f"[FlashCalib] start() → {ok}", flush=True)
        if not ok:
            self._lbl_val_icon.setText("\u2716")
            self._lbl_val_icon.setStyleSheet(_style(_RED, 16, bold=True))
            self._lbl_val_title.setText("Flash Calib: no camera connected")
            self._lbl_val_detail.setText("")
            self._lbl_val_spread.setText("")
            self._validation_bar.setVisible(True)
            self._validation_bar.raise_()
            QTimer.singleShot(5000, lambda: self._validation_bar.setVisible(False))
            return

        (self._btn_flash_check if measure_only else self._btn_flash).setText("\u26a1  Cancel")
        self._lbl_val_icon.setText("\u26a1")
        self._lbl_val_icon.setStyleSheet(_style(_GOLD, 16, bold=True))
        self._lbl_val_title.setText(f"Flash {'Check (measure only)' if measure_only else 'Calibration'} in progress… | Turn the light Off or On in a single action! | {roi_count}/{len(self.runtime.streams)} cameras with ROI set")
        self._lbl_val_detail.setText("0/0 cameras triggered · 0.0s")
        self._lbl_val_spread.setText("")
        self._validation_bar.setVisible(True)
        self._validation_bar.raise_()

    def _refresh_flash_calib(self):
        """Tick périodique de la calibration flash (no-op si inactive)."""
        if not self._flash_calib.is_running:
            return

        try:
            finished = self._flash_calib.tick()
        except Exception:
            import traceback
            print("[FlashCalib] EXCEPTION dans tick():", flush=True)
            traceback.print_exc()
            self._flash_calib.cancel()
            self._reset_flash_buttons()
            return
        det, total, elapsed = self._flash_calib.progress
        if not finished:
            self._lbl_val_detail.setText(
                f"{det}/{total} cameras triggered · {elapsed:.1f}s")
            return

        # ── Affichage du résultat final ────────────────────────────────
        self._reset_flash_buttons()
        measure_only = self._flash_measure_only
        check_tag = "  ·  CHECK, nothing applied" if measure_only else ""
        result = self._flash_calib.result
        if result is None:
            return

        n_det = len(result.detections)
        if n_det < 2:
            self._lbl_val_icon.setText("\u2716")
            self._lbl_val_icon.setStyleSheet(_style(_RED, 16, bold=True))
            self._lbl_val_title.setText(
                f"Flash Calib: {n_det} detection(s) — flash too weak or out of frame")
            missing = ", ".join(result.not_detected) or "—"
            self._lbl_val_detail.setText(f"Not detected: {missing}")
            self._lbl_val_spread.setText("")
            self._validation_bar.setVisible(True)
            QTimer.singleShot(15000,
                              lambda: self._validation_bar.setVisible(False))
            QMessageBox.warning(
                self, "Flash Calib — Failed",
                f"Only {n_det} camera(s) detected the brightness "
                f"change.\n\nNot detected: {missing}\n\n"
                "→ The contrast may have been too low, or the transition "
                "too gradual. Try switching the light off/on more sharply.")
            return

        spread = result.spread_ms

        # Seuils fixes basés sur la perception visuelle et la limite physique
        # de cette installation (jitter d'encodage Insta360 ≈ ±33ms/frame).
        # On n'utilise PAS actual_fps (fps de décodage) qui peut tomber à
        # 3.9 fps (après skips) et gonflerait le seuil OK à 256ms.
        # Seuils de référence :
        #   OK        < 80 ms   ≈ 2 frames Insta @ 30fps — pas de désync perçu
        #   ACCEPTABLE < 150 ms  ≈ 1 image de retard perçu sur clap rapide
        #   HIGH       ≥ 150 ms  → recalibration nécessaire
        ok_thr  = 80.0
        acc_thr = 150.0

        if spread < ok_thr:
            color, verdict = _GREEN, "VISUAL ALIGNMENT OK"
        elif spread < acc_thr:
            color, verdict = _ORANGE, "VISUAL OFFSET ACCEPTABLE"
        else:
            color, verdict = _RED, "VISUAL OFFSET HIGH"

        self._lbl_val_icon.setText("\u26a1")
        self._lbl_val_icon.setStyleSheet(_style(color, 16, bold=True))
        self._lbl_val_title.setText(
            f"{verdict}  ({n_det}/{n_det + len(result.not_detected)} cameras){check_tag}")

        # ── APPLICATION AUTOMATIQUE de la calibration ─────────────────────
        # L'offset flash mesure l'écart visuel réel (intrinsèque) de chaque
        # caméra. Comme cet offset n'est pas reproductible d'une session à
        # l'autre (ancrage NDI/RTCP), on l'applique à chaud : chaque caméra
        # reçoit un délai = (offset_max - offset_cam) pour que la plus en
        # avance attende les autres. Résultat : spread visuel → ~0.
        # Flash Check: nothing is applied, history untouched.
        applied = {} if measure_only else self._apply_flash_calibration(result)
        if applied and not applied.get("_rejected"):
            self._note_aligner_state_for_recording("flash calibration")

        # ── Mesure rejetée (flash mal détecté, outlier timestamps) ────────
        if applied.get("_rejected"):
            self._flash_reject_streak += 1
            reason = applied.get("_reason", "unknown")
            reset_hint = self._flash_reject_streak >= 3
            self._lbl_val_icon.setText("⊘")
            self._lbl_val_icon.setStyleSheet(_style(_RED, 16, bold=True))
            if reset_hint:
                self._lbl_val_title.setText(
                    "Repeated rejections — Reset Calib recommended")
                self._lbl_val_detail.setText(
                    f"{reason} · {self._flash_reject_streak} rejected in a row")
            else:
                self._lbl_val_title.setText(
                    "Measurement REJECTED — calibration unchanged")
                self._lbl_val_detail.setText(reason)
            self._lbl_val_spread.setText(f"Visual spread: {spread:.0f} ms")
            self._lbl_val_spread.setStyleSheet(_style(_RED, 14, bold=True, mono=True))
            self._validation_bar.setVisible(True)
            QTimer.singleShot(20000,
                              lambda: self._validation_bar.setVisible(False))
            msg = QMessageBox(self)
            msg.setWindowTitle("Flash Calib — Rejected")
            msg.setIcon(QMessageBox.Warning)
            body = [
                "<b>MEASUREMENT REJECTED</b>",
                "Calibration history and delays are unchanged.",
                "",
                f"Visual spread: <b>{spread:.0f} ms</b>",
                f"Reason: {reason}",
                "",
                "Likely causes: RTCP not yet stable, flash missed,",
                "or Insta skip-to-IDR. Wait a few seconds and retry.",
            ]
            if reset_hint:
                body.extend([
                    "",
                    "<b>Recommended:</b> click Reset Calib, wait until the",
                    "Insta streams are stable, then run Flash Calib again.",
                ])
            msg.setText("<br>".join(body))
            msg.setStandardButtons(QMessageBox.Ok)
            msg.show()
            # Trace console
            print("[FlashCalib] Results:", flush=True)
            for cid, ts in result.detections.items():
                name = self._cam_name_by_id.get(cid, cid)
                off = result.relative_offsets_ms.get(cid, 0.0)
                print(f"  {name:25s} flash @ {ts:.6f}  (+{off:.1f} ms)", flush=True)
            print(f"  Visual spread = {spread:.1f} ms  [REJECTED]", flush=True)
            return


        # Détail : par caméra, offset d'affichage relatif à la plus précoce.
        # L'offset affiché = retard visuel réel de cette caméra vs la référence.
        # Pour réduire l'offset d'une caméra en retard : diminuer son
        # display_delay_ms de la valeur indiquée (ou augmenter celui de la
        # caméra de référence du même montant).
        parts = []
        for cid, off in sorted(result.relative_offsets_ms.items(),
                                key=lambda x: x[1]):
            name = self._cam_name_by_id.get(cid, cid)
            parts.append(f"{name}: +{off:.0f}ms")
        if result.not_detected:
            parts.append("not detected: " + ", ".join(result.not_detected))
        self._lbl_val_detail.setText("   ".join(parts))

        self._lbl_val_spread.setText(f"Visual spread: {spread:.0f} ms")
        self._lbl_val_spread.setStyleSheet(_style(color, 14, bold=True, mono=True))

        self._validation_bar.setVisible(True)
        QTimer.singleShot(30000,
                          lambda: self._validation_bar.setVisible(False))

        # Popup modal pour s'assurer que le verdict est vu
        msg = QMessageBox(self)
        msg.setWindowTitle("Flash Check — Result (nothing applied)" if measure_only
                           else "Flash Calib — Result")
        icon_kind = (QMessageBox.Information if spread < ok_thr
                     else QMessageBox.Warning if spread < acc_thr
                     else QMessageBox.Critical)
        msg.setIcon(icon_kind)
        body = [f"<b>{verdict}</b>",
                f"Visual spread: <b>{spread:.0f} ms</b>",
                f"Thresholds: OK &lt; {ok_thr:.0f} ms  ·  "
                f"ACCEPTABLE &lt; {acc_thr:.0f} ms",
                f"Detected: {n_det} / {n_det + len(result.not_detected)}",
                "",
                "Per-camera offsets (relative to the earliest):"]
        for cid, off in sorted(result.relative_offsets_ms.items(),
                                key=lambda x: x[1]):
            name = self._cam_name_by_id.get(cid, cid)
            body.append(f"• {name}: +{off:.0f} ms")
        if result.not_detected:
            body.append("")
            body.append("Not detected: " + ", ".join(result.not_detected))
        msg.setText("<br>".join(body))
        msg.setStandardButtons(QMessageBox.Ok)
        #msg.show()
        msg.exec()#test

        # Trace console pour log/analyse a posteriori
        print("[FlashCalib] Results:", flush=True)
        for cid, ts in result.detections.items():
            name = self._cam_name_by_id.get(cid, cid)
            off = result.relative_offsets_ms.get(cid, 0.0)
            print(f"  {name:25s} flash @ {ts:.6f}  (+{off:.1f} ms)", flush=True)
        print(f"  Visual spread = {spread:.1f} ms"
              f"{'  [CHECK, nothing applied]' if measure_only else ''}", flush=True)
        if result.not_detected:
            print(f"  Not detected: {result.not_detected}", flush=True)

    def _on_record_toggle(self):
        if not self._recording:
            # ── Démarrer l'enregistrement ─────────────────────────────────
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self._record_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "recordings", f"record_{stamp}")
            os.makedirs(self._record_dir, exist_ok=True)
            print(f"[CamSync] Enregistrement d\u00e9marr\u00e9 \u2192 {self._record_dir}",
                  flush=True)
            self._record_start_mono = time.monotonic()
            self._lbl_rec_elapsed.setText("\u23fa  00:00")
            self._lbl_rec_elapsed.setVisible(True)
            self.setWindowTitle(
                f"Cam_Synchro \u2014 \u23fa REC")
            print("[CamSync] Recording format: YUV420p raw I420 — TMIV compatible",
                  flush=True)
            # Fichiers nommés par camera_id (spec R3) ; réglages lus par camera_id.
            settings_warnings: list[str] = []
            camera_settings = load_camera_settings(self.runtime.configs or {}, settings_warnings)
            for w in settings_warnings:
                print(f"[CamSync] Config warning: {w}", flush=True)
            writer = RecordingFileWriter(
                folder=self._record_dir,
                cameras=[camera_settings[cam.camera_id] for cam in self.runtime.streams],
                time_reference_camera_id=self.runtime.aligner.reference_camera_id,
            )

            self._last_snap_ntp = 0.0
            self._rec_queue  = queue.Queue(maxsize=8)
            self._rec_worker = RecordingWorker(snapshot_queue=self._rec_queue, writer=writer)
            self._note_aligner_state_for_recording("start")
            self._rec_worker.start()
            if not self.runtime.aligner.is_enabled:
                self._show_validation_message(
                    "\u26a0", _ORANGE, "Recording WITHOUT stream alignment",
                    "Align streams for a synchronised recording; these snapshots are flagged in snapshots.csv.",
                    "", 10000)

            # Activer le flag après avoir démarré le worker
            self._recording = True
            self._btn_record.setText("\u23f9  Stop")
            self._btn_record.setStyleSheet(f"""
                QPushButton {{
                    background-color: {_BG3}; color: {_RED};
                    border: 1px solid {_RED}; border-radius: 4px;
                    font-size: 11px; font-weight: bold;
                }}
                QPushButton:hover {{ background-color: {_BG2}; }}
            """)
        else:
            # ── Arrêter l'enregistrement ────────────────────────────────
            # 1. Couper le flux de snapshots vers la queue
            self._recording = False
            elapsed = time.monotonic() - self._record_start_mono

            # 2. Sentinel → flush encodeurs → fermer containers → join
            if self._rec_queue is not None and self._rec_worker is not None:
                self._note_aligner_state_for_recording("stop")
                self._rec_queue.put(None)
                self._rec_worker.join(timeout=30.0)
                if self._rec_worker.is_alive():
                    print("[CamSync] WARNING: RecordingWorker still active after 30s",
                          flush=True)

            written = self._rec_worker.written if self._rec_worker else 0
            dropped = self._rec_worker.dropped if self._rec_worker else 0
            manifest = self._rec_worker.manifest if self._rec_worker else None
            rec_error = self._rec_worker.error if self._rec_worker else ""
            self._rec_worker = None
            self._rec_queue  = None

            print(f"[CamSync] Recording stopped — files saved to: {self._record_dir}",
                  flush=True)
            print(f"[CamSync] Duration: {elapsed:.1f}s — "
                  f"{written} snapshots written, {dropped} dropped", flush=True)
            summary_parts = []
            fps_real = (written / elapsed) if elapsed > 0 else 0.0
            for cam in self.runtime.streams:
                info = manifest.cameras.get(cam.camera_id) if manifest else None
                frames = info.frame_count if info else 0
                flags = f"  FLAGGED: {'; '.join(info.flagged)}" if info and info.flagged else ""
                print(f"[CamSync]   {cam.name:<22}  {frames:5d} frames  "
                      f"({fps_real:5.1f} snapshots/s avg){flags}", flush=True)
                summary_parts.append(f"{cam.name}: {frames} frames{' (flagged)' if flags else ''}")
            if written == 0 and not rec_error:
                rec_error = "Nothing written: some camera never delivered a frame."

            # Affiche le résumé dans la barre de validation pendant 15 s
            try:
                self._lbl_val_icon.setText("\u23fa")
                self._lbl_val_icon.setStyleSheet(_style(_GREEN, 16, bold=True))
                m = int(elapsed // 60); s = int(elapsed % 60)
                self._lbl_val_title.setText(
                    f"Recording finished  {m:02d}:{s:02d}  ({len(self.runtime.streams)} cameras)")
                self._lbl_val_detail.setText(rec_error or "   ".join(summary_parts))
                self._lbl_val_spread.setText(f"Saved → {self._record_dir}")
                self._validation_bar.setVisible(True)
                QTimer.singleShot(15000,
                                  lambda: self._validation_bar.setVisible(False))
            except Exception:
                pass

            self.setWindowTitle("Cam_Synchro")
            self._lbl_rec_elapsed.setVisible(False)

            self._btn_record.setText("\u23fa  Record")
            self._btn_record.setStyleSheet(f"""
                QPushButton {{
                    background-color: {_RED}; color: white;
                    border: none; border-radius: 4px;
                    font-size: 11px; font-weight: bold;
                }}
                QPushButton:hover {{ background-color: #da3633; }}
                QPushButton:pressed {{ background-color: #b62324; }}
            """)

    def _on_pose_calibration(self):
        """Opens (or raises) the pose calibration window. It reads this app's live streams at each
        capture, so a restart from Manage Streams is picked up."""
        if self._pose_calibration_window is None:
            from models.model_environment import load_model_environments
            from pose_calibration.pose_calibration_window import PoseCalibrationWindow
            self._pose_calibration_window = PoseCalibrationWindow(
                stream_provider=lambda: {stream.camera_id: stream for stream in self.runtime.streams},
                settings_provider=lambda: load_camera_settings(self.runtime.configs or {}),
                model_environments=load_model_environments(self.runtime.configs or {}))
        self._pose_calibration_window.show()
        self._pose_calibration_window.raise_()
        self._pose_calibration_window.activateWindow()

    def _on_align_toggle(self):
        self.runtime.aligner.toggle()
        self._note_aligner_state_for_recording(
            "alignment on" if self.runtime.aligner.is_enabled else "alignment off")
        if self.runtime.aligner.is_enabled:
            self._btn_align.setText("\u2713  Aligned")
            self._btn_align.setStyleSheet(f"""
                QPushButton {{
                    background-color: {_BG3}; color: {_GREEN};
                    border: 1px solid {_GREEN}; border-radius: 4px;
                    font-size: 11px; font-weight: bold;
                }}
                QPushButton:hover {{ background-color: {_BG2}; }}
            """)
        else:
            self._btn_align.setText("\u27f3  Align streams")
            self._btn_align.setStyleSheet(f"""
                QPushButton {{
                    background-color: #238636; color: white;
                    border: none; border-radius: 4px;
                    font-size: 11px; font-weight: bold;
                }}
                QPushButton:hover {{ background-color: {_GREEN}; }}
            """)

    # ── Camera Setup ─────────────────────────────────────────────────────────
    
    def _on_manage_streams(self):
        sd = SettingsDialog(self)
        if sd.exec_():
            self.runtime.restart()

    # ── Geometric calibration ────────────────────────────────────────────────

    def rebuild_graph_state(self):

        _PLOT_COLORS = [
            "#58a6ff",
            "#3fb950",
            "#f85149",
            "#bc8cff",
            "#ff7b72",
            "#79c0ff",
            "#56d364",]

        # Clear existing curves

        for curve in self._plot_curves.values():
            try:
                self._plot_widget.removeItem(curve)
            except Exception:
                pass
        for curve in self._plot_curves_raw.values():
            try:
                self._plot_widget_raw.removeItem(curve)
            except Exception:
                pass

        self._plot_curves.clear()
        self._plot_curves_raw.clear()
        self._plot_history.clear()
        self._plot_history_raw.clear()

        # Rebuild camera name map
        self._cam_name_by_id = {
            c.camera_id: c.name
            for c in self.runtime.streams
        }
        
        # Reset histories
        self._plot_time_history = deque(maxlen=300)

        # Recreate curves
        if len(self.runtime.streams) <= 1:
            return

        ref_name = self.runtime.streams[0].name

        for idx, cam in enumerate(self.runtime.streams[1:]):

            color = _PLOT_COLORS[idx % len(_PLOT_COLORS)]

            # Visual desync graph
            self._plot_curves[cam.camera_id] = self._plot_widget.plot(
                pen=pg.mkPen(color, width=2),
                name=f"{cam.name} - {ref_name}",
            )

            self._plot_history[cam.camera_id] = deque(maxlen=300)

            # Raw residual graph
            self._plot_curves_raw[cam.camera_id] = self._plot_widget_raw.plot(
                pen=pg.mkPen(color, width=2),
                name=f"{cam.name} - {ref_name}",
            )

            self._plot_history_raw[cam.camera_id] = deque(maxlen=300)

        # Reset markers/history
        for _, plot_widget, marker in self._align_markers:
            try:
                plot_widget.removeItem(marker)
            except Exception:
                pass

        self._align_markers.clear()
        self._plot_t0 = 0.0
        self._max_off_window.clear()
        self._last_align_state = self.runtime.aligner.is_enabled

        self._flash_calib = FlashCalibrator(self.runtime.streams)
        
        print(f"[GUI] Graph state rebuilt for {len(self.runtime.streams)} cameras.",flush=True,)
    
    def rebuild_grid(self):

        while self.grid.count():
            item = self.grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self._cam_widgets.clear()

        n      = len(self.runtime.streams)
        nb_col = math.ceil(math.sqrt(n))

        self._cam_widgets: dict[str, CameraWidget] = {}
        for idx, cam in enumerate(self.runtime.streams):
            cw = CameraWidget(idx, cam)
            self.grid.addWidget(cw, idx // nb_col, idx % nb_col)
            self._cam_widgets[cam.camera_id] = cw
        
        self.rebuild_graph_state()
        
    # ── Fermeture propre ──────────────────────────────────────────────────────

    def closeEvent(self, event):

        try:
            self._plot_widget.close()
            self._plot_widget.deleteLater()

            self._plot_widget_raw.close()
            self._plot_widget_raw.deleteLater()
        except Exception as e:
            print(e)

        from PyQt5.QtWidgets import QApplication

        if self._pose_calibration_window is not None:      # cancels a running model, if any
            self._pose_calibration_window.close()

        for t in (self._timer_video, self._timer_metrics,
                  self._timer_flash, self._timer_rec):
            t.stop()

        # Arrêt propre du thread de push d'enregistrement.
        try:
            self._rec_push_stop.set()
            if self._rec_push_thread is not None:
                self._rec_push_thread.join(timeout=2.0)
        except Exception:
            pass
        # Fermer le worker d'enregistrement si actif
        if self._recording:
            self._recording = False
            if self._rec_queue is not None and self._rec_worker is not None:
                self._rec_queue.put(None)
                self._rec_worker.join(timeout=10.0)
            self._rec_worker = None
            self._rec_queue  = None
        for widget in QApplication.allWidgets():
            try:
                widget.deleteLater()
            except Exception:
                pass
        QApplication.quit()
        event.accept()
