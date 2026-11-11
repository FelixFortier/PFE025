# ══════════════════════════════════════════════════════════════════════════════
# ANNOTATED COPY of calibration/parameter_engine.py – documentation only.
#
# Job of this file: the calibration "brain", with no user interface.
#   - keeps one CameraEntry per stream of the app,
#   - runs the background detection (which cameras see the board),
#   - takes captures (saves the picture + where the corners are),
#   - runs the intrinsic and extrinsic calibrations,
#   - reads and writes calibration_data/calibration.json.
#
# Used by: calibration_window.py (creates one engine, calls its methods).
# Uses:    pattern.py (detection, board points), views.py (rendering, rays,
#          pose solving), and the app's stream objects (latest_frame()).
#
# Threads involved (README section 5):
#   - the Qt thread (window) calls the public methods,
#   - one "scheduler" thread decides which detection to run next,
#   - a pool of 2 "detection" threads runs the detections,
#   - captures and calibrations run in a worker thread started by the window.
# A lock (self._lock) protects the capture list and the results while they
# are changed and saved.
# ══════════════════════════════════════════════════════════════════════════════
"""
parameter_engine.py – ParameterFindingEngine.

Finds the intrinsic and extrinsic parameters of the cameras already
streamed by the app, from a checkerboard shown to them. No Qt dependency.

Workflow
--------
* A low-priority background loop checks every camera for the pattern
  (about once per second per camera, faster for the camera/view selected
  in the window).
* Intrinsic captures (perspective cameras only): many pictures of one
  camera with the board tilted in different ways. They give the focal
  length, principal point and distortion (cv2.calibrateCamera, 3 radial
  coefficients, no tangential: same model as the old MATLAB code).
* Extrinsic captures: one click saves a frame from every camera that sees
  the board. The board must stay STILL (ideally on a wall) during all the
  extrinsic captures. Every camera position is expressed in the board frame.
* Panoramas need no intrinsics. Stereo panoramas (Suometry) use both eyes
  together, which mostly cancels the omnistereo offset of each eye.

Board frame: origin = first inner corner (red dot in the preview), X along
a row of `cols` corners, Y along a column, Z into the board. Metres.
An odd x odd board (11 x 7) looks the same when turned 180°: the origin is
taken as the corner that appears higher in the image, which assumes
roughly upright cameras and a board on a wall.

Everything is saved in calibration_data/calibration.json, with pictures in
calibration_data/images/<camera_id>/{intrinsic,extrinsic}/.
"""

# Lets type hints like "Capture | None" refer to classes defined later.
from __future__ import annotations

import ctypes                 # to call the Windows thread-priority function
import datetime
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# "from . import" = from this same package (calibration/).
from . import pattern
from .pattern import PatternSpec
from .views import (ViewRenderer, eyes_for, frame_pixels_to_rays,
                    is_panorama, normalize_projection, solve_pose,
                    view_by_name, views_for)

# Synchronisation/calibration_data/, next to the calibration/ folder,
# whatever the current working directory is.
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "calibration_data"

# Settings (README section 7).
MIN_INTRINSIC_PICTURES = 10
PREVIEW_MAX_SIDE = 960         # size of the preview and the selected-view check
# KNOWN ISSUE: smaller than PREVIEW_MAX_SIDE, and both checks write to the same
# result, so a board found at 960 px but missed at 720 px makes the result
# alternate: blinking preview, red outline when the camera is not selected
# (README, known issue 1).
BACKGROUND_MAX_SIDE = 720      # size used by the background check
CAMERA_CHECK_PERIOD_S = 1.0    # every camera is checked this often
SELECTED_CHECK_PERIOD_S = 0.3  # the selected camera/view is checked this often
DETECTION_EXPIRY_S = 3.0       # older detection results count as unknown
DISAGREEMENT_WARNING_M = 0.05  # warn if captures disagree by more than this


# Run at the start of every detection thread. Detection is less urgent than
# decoding the video streams, so it asks the operating system to run it only
# when there is spare CPU. Any failure is ignored: it is only an optimisation.
def _lower_thread_priority():
    """Best effort: lets the video decoders run before the detection."""
    try:
        if os.name == "nt":                       # Windows
            kernel32 = ctypes.windll.kernel32
            below_normal = -1                     # THREAD_PRIORITY_BELOW_NORMAL
            kernel32.SetThreadPriority(kernel32.GetCurrentThread(), below_normal)
        else:                                     # Linux / macOS
            os.nice(5)
    except Exception:
        pass


# Ids of captures and extrinsic clicks. Readable and sortable by time.
# %f gives microseconds (6 digits); [:3] keeps milliseconds.
def _new_id() -> str:
    """Id based on the current time, e.g. 20261112_153012_123."""
    now = datetime.datetime.now()
    return now.strftime("%Y%m%d_%H%M%S_") + now.strftime("%f")[:3]


# Date and time written in the JSON, e.g. "2026-11-12T15:30:12".
def _now_text() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


# ══════════════════════════════════════════════════════════════════════════════
#  Data
# ══════════════════════════════════════════════════════════════════════════════
# Small record classes. Why each exists: README section 5.

@dataclass
class Detection:
    eye: str                   # "mono", "left" or "right"
    view: str                  # name of the view it was found in
    corner_pixels: np.ndarray  # (N, 2) corner positions in the saved frame

    # numpy arrays cannot be written to JSON: tolist() turns them into plain
    # lists. Rounded to 0.001 px to keep the file readable.
    def to_dict(self) -> dict:
        return {"eye": self.eye,
                "view": self.view,
                "corner_pixels": np.round(self.corner_pixels, 3).tolist()}

    @classmethod
    def from_dict(cls, values: dict) -> "Detection":
        corner_pixels = np.asarray(values["corner_pixels"], np.float64)
        return cls(values["eye"], values["view"], corner_pixels)


@dataclass
class Capture:
    id: str
    mode: str                     # "intrinsic" or "extrinsic"
    camera_id: str
    camera_name: str
    image_path: str               # relative to the data folder
    image_size_px: tuple[int, int]  # (width, height)
    timestamp: float
    # field(default_factory=list): every Capture gets its own new list
    # (a plain "= []" default would be shared by all of them).
    detections: list[Detection] = field(default_factory=list)
    click_id: str = ""            # extrinsic: same for all cameras of one click

    def to_dict(self) -> dict:
        detections = []
        for detection in self.detections:
            detections.append(detection.to_dict())
        return {"id": self.id,
                "mode": self.mode,
                "camera_id": self.camera_id,
                "camera_name": self.camera_name,
                "image_path": self.image_path,
                "image_size_px": list(self.image_size_px),
                "timestamp": self.timestamp,
                "click_id": self.click_id,
                "detections": detections}

    # .get(key, default) is used for the keys that may be missing, so a
    # slightly incomplete record still loads.
    @classmethod
    def from_dict(cls, values: dict) -> "Capture":
        detections = []
        for detection_values in values.get("detections", []):
            detections.append(Detection.from_dict(detection_values))
        return cls(id=values["id"],
                   mode=values["mode"],
                   camera_id=values["camera_id"],
                   camera_name=values.get("camera_name", values["camera_id"]),
                   image_path=values["image_path"],
                   image_size_px=tuple(values["image_size_px"]),
                   timestamp=values.get("timestamp", 0.0),
                   detections=detections,
                   click_id=values.get("click_id", ""))


# Result of the last live check of one view. Never saved to the file.
@dataclass
class ViewDetectionResult:
    found: bool
    corners: np.ndarray | None   # in pixels of the image it was found in
    checked_at: float            # time.monotonic()
    render_size: int = 0         # longest side of that image


# The engine's record of one camera. The stream object comes from the app
# (NdiCameraStream or RtpCameraStream); only its camera_id, name and
# latest_frame() are used.
@dataclass
class CameraEntry:
    stream: object
    camera_id: str
    name: str
    projection: str
    last_check: float = 0.0       # time of the last background check started
    has_frame: bool = False       # False if the last check got no frame
    detection_by_view: dict[str, ViewDetectionResult] = field(default_factory=dict)

    @property
    def is_panorama(self) -> bool:
        return is_panorama(self.projection)


@dataclass
class CalibrationPlan:
    cameras_used: list[tuple[str, str]]     # (camera name, detail)
    cameras_skipped: list[tuple[str, str]]  # (camera name, reason)


# ══════════════════════════════════════════════════════════════════════════════
#  Engine
# ══════════════════════════════════════════════════════════════════════════════

class ParameterFindingEngine:

    # streams:     runtime.streams from main.py (the cameras running now).
    # projections: {camera_id: "perspective" / "equirect" / ...}, built by
    #              gui.py from the "projection" attribute of each model.
    # data_dir:    where calibration.json and the pictures go (the tests pass
    #              a temporary folder).
    def __init__(self, streams, projections: dict[str, str],
                 data_dir: Path | str = DEFAULT_DATA_DIR):
        self.data_dir = Path(data_dir)
        self.json_path = self.data_dir / "calibration.json"

        # One CameraEntry per stream, kept both as a list (for the window's
        # display order) and by id (for fast lookup).
        self.cameras: list[CameraEntry] = []
        self._camera_by_id: dict[str, CameraEntry] = {}
        for stream in streams:
            projection = normalize_projection(projections.get(stream.camera_id))
            camera = CameraEntry(stream, stream.camera_id, stream.name, projection)
            self.cameras.append(camera)
            self._camera_by_id[camera.camera_id] = camera

        self.board = PatternSpec()                # replaced by load() if saved
        self.captures: list[Capture] = []
        self.parameters: dict[str, dict] = {}   # camera_id -> results

        # RLock: a lock the same thread may take again while already holding
        # it. No method does that today (a plain Lock would work); RLock only
        # avoids a deadlock if a locked block ever calls save().
        self._lock = threading.RLock()
        self._renderer = ViewRenderer()
        # Camera and view shown in the window's preview (set_selected).
        self._selected_camera_id: str | None = None
        self._selected_view_name: str | None = None
        self._last_selected_check = 0.0
        # Set by stop(): tells the threads to finish.
        self._stop_event = threading.Event()
        self._scheduler_thread: threading.Thread | None = None
        self._detection_pool: ThreadPoolExecutor | None = None
        # Restore the board, captures and results of earlier sessions.
        self.load()

    # ── saving and loading ──────────────────────────────────────────────────

    # Reads calibration.json if it exists. A broken file is reported and
    # ignored (the engine starts empty) instead of stopping the window.
    def load(self):
        if not self.json_path.exists():
            return
        try:
            data = json.loads(self.json_path.read_text(encoding="utf-8"))
        except Exception as error:
            print(f"[Calib] cannot read {self.json_path}: {error}", flush=True)
            return
        with self._lock:
            self.board = PatternSpec.from_dict(data.get("pattern"))
            self.parameters = data.get("cameras", {})
            self.captures = []
            for capture_values in data.get("captures", []):
                # A capture whose picture was deleted by hand is dropped.
                image_file = self.data_dir / capture_values["image_path"]
                if image_file.exists():
                    self.captures.append(Capture.from_dict(capture_values))

    # Writes everything to calibration.json. Called after every capture,
    # deletion, calibration and board change, so nothing is lost if the app
    # stops. Format: README section 6.
    def save(self):
        # Build the data while holding the lock, so a capture added by another
        # thread at the same moment cannot leave it half-updated.
        with self._lock:
            captures = []
            for capture in self.captures:
                captures.append(capture.to_dict())
            data = {
                "version": 2,
                "updated": _now_text(),
                "units": "metres",
                "board_frame": "origin = first inner corner (red dot), "
                               "X along a row of 'cols' corners, "
                               "Y along a column, Z into the board",
                "camera_frame": "X right, Y down, Z forward. Panorama: "
                                "forward = image centre, up = top row",
                "pattern": self.board.to_dict(),
                "cameras": self.parameters,
                "captures": captures,
            }
        self.data_dir.mkdir(parents=True, exist_ok=True)
        # write to a temporary file first so a crash never leaves half a file
        # os.replace then swaps it in place in one step.
        temporary_path = self.json_path.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(temporary_path, self.json_path)

    # ── board settings ──────────────────────────────────────────────────────

    # Existing captures store corners of the current board; changing the
    # board would make them meaningless, so it is locked once captures exist.
    def can_change_pattern(self) -> bool:
        """The board can only be changed while there are no captures."""
        return len(self.captures) == 0

    # Called by the window when a board spinbox changes. Returns False (and
    # changes nothing) if locked. Old live results are cleared because they
    # were found with the old board size.
    def set_pattern(self, board: PatternSpec) -> bool:
        with self._lock:
            if not self.can_change_pattern():
                return False
            self.board = board
            for camera in self.cameras:
                camera.detection_by_view.clear()
        return True

    # ── background detection ────────────────────────────────────────────────

    # Called once by the window after it is built. Creates the 2 detection
    # threads and the scheduler thread. Calling it twice does nothing.
    # daemon=True: the thread does not keep the app alive at exit.
    def start(self):
        if self._scheduler_thread is not None:
            return
        self._stop_event.clear()
        self._detection_pool = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="CalibDetect",
            initializer=_lower_thread_priority)
        self._scheduler_thread = threading.Thread(
            target=self._scheduler_loop, daemon=True, name="CalibScheduler")
        self._scheduler_thread.start()

    # Called by the window when it closes.
    # The scheduler notices the stop event within about 30 ms, so join()
    # normally returns at once (3 s is only a safety limit).
    # shutdown(wait=False) does not wait for a detection already running: it
    # finishes in the background. A capture or calibration started by the
    # window is not stopped either (it runs in the window's own thread).
    # KNOWN ISSUE: closing with X was reported as not working properly; cause
    # not reproduced yet (README, known issue 3).
    def stop(self):
        self._stop_event.set()
        if self._scheduler_thread is not None:
            self._scheduler_thread.join(timeout=3)
            self._scheduler_thread = None
        if self._detection_pool is not None:
            # cancel_futures=True drops detections that have not started yet.
            self._detection_pool.shutdown(wait=False, cancel_futures=True)
            self._detection_pool = None

    # Called by the window when the user clicks a camera or picks a view.
    # Resetting _last_selected_check makes the scheduler check it right away.
    def set_selected(self, camera_id: str | None, view_name: str | None = None):
        """Camera and view shown in the preview: checked more often."""
        camera = self._camera_by_id.get(camera_id)
        if camera is None:
            self._selected_camera_id = None
            self._selected_view_name = None
            return
        self._selected_camera_id = camera_id
        # view_by_name corrects an unknown view name to the first view.
        self._selected_view_name = view_by_name(camera.projection,
                                                view_name or "").name
        self._last_selected_check = 0.0

    # Runs in the scheduler thread until stop(). Every 30 ms it looks at its
    # two "slots" and starts a new job in a slot whose job has finished:
    #   - selected slot:   the selected view, every 0.3 s, at 960 px;
    #   - background slot: all views of the camera that waited the longest,
    #                      at most once per second per camera, at 720 px.
    # A "job" is a Future: an object representing work running in the pool,
    # with done() and exception().
    def _scheduler_loop(self):
        """Starts detection jobs. At most one job for the selected view and
        one background job run at the same time, so the selected view never
        waits behind a queue of background jobs."""
        _lower_thread_priority()
        selected_job = None
        background_job = None
        while not self._stop_event.is_set():
            # monotonic(): a clock that never jumps (unlike the wall clock),
            # used for all the timing here.
            now = time.monotonic()

            if selected_job is None or selected_job.done():
                self._report_job_error(selected_job)
                selected_job = None
                if self._selected_camera_id is not None:
                    if now - self._last_selected_check >= SELECTED_CHECK_PERIOD_S:
                        selected_job = self._start_selected_check()
                        self._last_selected_check = now

            if background_job is None or background_job.done():
                self._report_job_error(background_job)
                background_job = None
                camera = self._camera_waiting_longest(now)
                if camera is not None:
                    camera.last_check = now
                    # submit(function, arguments...) runs the function in a
                    # pool thread and returns the Future at once.
                    background_job = self._detection_pool.submit(
                        self._detect_pattern_in_views, camera,
                        views_for(camera.projection), BACKGROUND_MAX_SIDE)

            # Sleep 30 ms, but wake up immediately if stop() is called.
            self._stop_event.wait(0.03)

    def _start_selected_check(self):
        camera = self._camera_by_id[self._selected_camera_id]
        view = view_by_name(camera.projection, self._selected_view_name)
        return self._detection_pool.submit(
            self._detect_pattern_in_views, camera, [view], PREVIEW_MAX_SIDE)

    # Among the cameras not checked for at least CAMERA_CHECK_PERIOD_S, the
    # one checked the longest ago. Cameras are therefore checked in turn.
    def _camera_waiting_longest(self, now: float) -> CameraEntry | None:
        """Camera due for a check that waited the longest, or None."""
        oldest_camera = None
        for camera in self.cameras:
            if now - camera.last_check < CAMERA_CHECK_PERIOD_S:
                continue
            if oldest_camera is None or camera.last_check < oldest_camera.last_check:
                oldest_camera = camera
        return oldest_camera

    # An error inside a pool thread is kept in its Future and would be lost
    # silently; this prints it in the console.
    @staticmethod
    def _report_job_error(job):
        if job is None:
            return
        error = job.exception()
        if error is not None:
            print(f"[Calib] detection error: {error!r}", flush=True)

    # The most recent decoded image of a camera, or None. latest_frame()
    # returns a TimestampedFrame (gst_camera_stream.py); only its image is
    # needed here. Any error from the stream counts as "no frame".
    def _get_latest_frame(self, camera: CameraEntry) -> np.ndarray | None:
        try:
            timestamped_frame = camera.stream.latest_frame()
        except Exception:
            return None
        if timestamped_frame is None:
            return None
        return timestamped_frame.frame

    # The actual live check, run in a pool thread. For each view: render it,
    # look for the board, store the result.
    # KNOWN ISSUE: the selected check (960 px) and the background check
    # (720 px) both write camera.detection_by_view[view.name]; their results
    # can alternate (README, known issue 1).
    def _detect_pattern_in_views(self, camera: CameraEntry, views, max_side: int):
        frame = self._get_latest_frame(camera)
        camera.has_frame = frame is not None
        if frame is None:
            return
        first_eye = eyes_for(camera.projection)[0]   # live check: one eye only
        for view in views:
            if self._stop_event.is_set():
                return                      # window closing: stop early
            image, _ = self._renderer.render(frame, camera.projection, view,
                                             first_eye, max_side)
            corners = pattern.detect_fast(image, self.board)
            camera.detection_by_view[view.name] = ViewDetectionResult(
                found=corners is not None,
                corners=corners,
                checked_at=time.monotonic(),
                render_size=max(image.shape[:2]))

    # ── state for the window ────────────────────────────────────────────────

    def camera(self, camera_id: str) -> CameraEntry | None:
        return self._camera_by_id.get(camera_id)

    # Decides the colour of a camera's outline in the window:
    #   no_frame  -> grey (the stream gives no image)
    #   unknown   -> grey (not checked recently)
    #   found     -> green (at least one view sees the board)
    #   not_found -> red
    def camera_detection_state(self, camera_id: str) -> str:
        """'no_frame', 'unknown', 'found' or 'not_found'."""
        camera = self._camera_by_id[camera_id]
        # "camera.last_check and ...": only once it has been checked at least
        # once (last_check is 0.0 before the first check).
        if camera.last_check and not camera.has_frame:
            return "no_frame"
        recent_results = self._recent_detection_results(camera)
        if not recent_results:
            return "unknown"
        if True in recent_results.values():
            return "found"
        return "not_found"

    # For the "(seen)" marks in a panorama's view dropdown.
    def view_detection_states(self, camera_id: str) -> dict[str, bool]:
        """{view name: pattern seen} for the recently checked views."""
        return self._recent_detection_results(self._camera_by_id[camera_id])

    # {view name: found} keeping only results younger than DETECTION_EXPIRY_S.
    # list(...) takes a copy first, because a detection thread may add to the
    # dictionary while this loop runs.
    def _recent_detection_results(self, camera: CameraEntry) -> dict[str, bool]:
        now = time.monotonic()
        recent_results = {}
        for view_name, result in list(camera.detection_by_view.items()):
            if now - result.checked_at <= DETECTION_EXPIRY_S:
                recent_results[view_name] = result.found
        return recent_results

    # Called by the window every 100 ms. The image is rendered fresh from
    # the latest frame; the board drawn on it comes from the last live check
    # of that view (no detection is run here, to keep the window fluid).
    def render_preview(self, camera_id: str, view_name: str
                       ) -> tuple[np.ndarray | None, bool]:
        """Latest frame of the view, with the detected board drawn on it.

        Returns (image or None, pattern detected).
        """
        camera = self._camera_by_id[camera_id]
        frame = self._get_latest_frame(camera)
        if frame is None:
            return None, False
        view = view_by_name(camera.projection, view_name)
        first_eye = eyes_for(camera.projection)[0]
        image, _ = self._renderer.render(frame, camera.projection, view,
                                         first_eye, PREVIEW_MAX_SIDE)
        # copy(): for a perspective camera small enough not to be resized, the
        # "view" is the stream's own frame, which must not be drawn on.
        image = image.copy()

        result = camera.detection_by_view.get(view.name)
        if result is None or not result.found:
            return image, False
        # Only show a detection younger than 1 s, so the drawing does not lag
        # far behind a moving board. The returned True is what enables the
        # Capture button.
        if time.monotonic() - result.checked_at > 1.0:
            return image, False
        # the detection may come from a smaller image: rescale the corners
        scale = max(image.shape[:2]) / result.render_size
        corners = (result.corners * scale).astype(np.float32)
        pattern.draw(image, self.board, corners)
        return image, True

    # ── captures ────────────────────────────────────────────────────────────

    def intrinsic_picture_count(self, camera_id: str) -> int:
        count = 0
        for capture in self.captures:
            if capture.mode == "intrinsic" and capture.camera_id == camera_id:
                count += 1
        return count

    # Intrinsic capture of the selected camera (run in the window's worker
    # thread). Detects the board precisely at full resolution and saves the
    # picture only if it is found.
    def capture_intrinsic(self, camera_id: str) -> Capture | None:
        """Picture of one perspective camera. None if no pattern found."""
        camera = self._camera_by_id[camera_id]
        if camera.is_panorama:
            raise ValueError("panoramas have no intrinsic calibration")
        frame = self._get_latest_frame(camera)
        if frame is None:
            return None
        # Own copy: the stream may reuse or replace its frame meanwhile.
        frame = frame.copy()
        corners = pattern.detect_precise(frame, self.board)
        if corners is None:
            return None
        # (N, 1, 2) -> (N, 2): one row per corner.
        detection = Detection("mono", "main", corners.reshape(-1, 2))
        return self._save_capture(camera, "intrinsic", frame, [detection])

    # Extrinsic capture (run in the window's worker thread): every camera,
    # not only the selected one. Each camera that sees the board gets its own
    # Capture; all of them share the same click_id.
    def capture_extrinsic(self) -> list[Capture]:
        """Saves a frame of every camera that sees the pattern."""
        click_id = _new_id()
        # Take the frames and the live results first: the precise detection
        # below takes a few seconds and the live results would expire.
        # (Taking all frames first also keeps them close together in time.)
        frames = {}
        live_results = {}
        for camera in self.cameras:
            frames[camera.camera_id] = self._get_latest_frame(camera)
            live_results[camera.camera_id] = self._recent_detection_results(camera)

        saved_captures = []
        for camera in self.cameras:
            frame = frames[camera.camera_id]
            if frame is None:
                continue
            frame = frame.copy()
            detections = self._detect_pattern_precisely(
                camera, frame, live_results[camera.camera_id])
            # A camera that does not see the board is simply not saved.
            if detections:
                capture = self._save_capture(camera, "extrinsic", frame,
                                             detections, click_id)
                saved_captures.append(capture)
        return saved_captures

    # Precise detection for one camera at extrinsic capture. Returns the
    # corners in pixels of the FULL frame (not of a view).
    def _detect_pattern_precisely(self, camera: CameraEntry, frame,
                                  live_results: dict[str, bool]
                                  ) -> list[Detection]:
        """At most one detection per eye, in full-frame pixels."""
        # Perspective camera: search the whole frame directly.
        if not camera.is_panorama:
            corners = pattern.detect_precise(frame, self.board)
            if corners is None:
                return []
            return [Detection("mono", "main", corners.reshape(-1, 2))]

        # Search the views where the live check saw the board, and the
        # views not checked recently (unknown).
        # (Precise detection at full resolution is slow, half a second or
        # more per view, so views known NOT to contain the board are skipped.)
        view_names = []
        for view in views_for(camera.projection):
            # .get(name, True): a view with no recent result counts as
            # "maybe", so it is searched.
            seen_or_unknown = live_results.get(view.name, True)
            if seen_or_unknown:
                view_names.append(view.name)
        # The view the user is looking at is always searched.
        if camera.camera_id == self._selected_camera_id:
            if self._selected_view_name not in view_names:
                view_names.append(self._selected_view_name)
        if not view_names:
            return []

        # The Suometry has two eyes: one detection per eye. Both eyes are
        # searched in the same views (the live check only looked at the
        # first eye).
        detections = []
        for eye in eyes_for(camera.projection):
            best_detection = None
            best_distance_to_centre = None
            for view_name in view_names:
                view = view_by_name(camera.projection, view_name)
                # None = full resolution, for the best corner accuracy.
                image, geometry = self._renderer.render(
                    frame, camera.projection, view, eye, None)
                corners = pattern.detect_precise(image, self.board)
                if corners is None:
                    continue
                # if several views see the board, keep the one where it is
                # the most central (least stretched)
                corners_px = corners.reshape(-1, 2)
                board_centre = corners_px.mean(axis=0)
                # Views are square, so centre_px is both the x and y centre;
                # numpy subtracts it from both coordinates.
                distance_to_centre = np.linalg.norm(board_centre - geometry.centre_px)
                if best_detection is None or distance_to_centre < best_distance_to_centre:
                    frame_pixels = geometry.view_pixels_to_frame_pixels(corners_px)
                    best_detection = Detection(eye, view_name, frame_pixels)
                    best_distance_to_centre = distance_to_centre
            if best_detection is not None:
                detections.append(best_detection)
        return detections

    # Writes the picture to images/<camera_id>/<mode>/<id>.jpg, adds the
    # Capture to the list and saves the JSON.
    def _save_capture(self, camera, mode, frame, detections, click_id=""
                      ) -> Capture:
        capture_id = _new_id()
        relative_path = Path("images") / camera.camera_id / mode / f"{capture_id}.jpg"
        full_path = self.data_dir / relative_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        # JPEG quality 95: the corners are already detected and stored, the
        # picture is kept for checking and re-use.
        cv2.imwrite(str(full_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

        frame_height, frame_width = frame.shape[:2]
        capture = Capture(id=capture_id,
                          mode=mode,
                          camera_id=camera.camera_id,
                          camera_name=camera.name,
                          # as_posix(): forward slashes, same on every system
                          image_path=relative_path.as_posix(),
                          image_size_px=(frame_width, frame_height),
                          timestamp=time.time(),
                          detections=detections,
                          click_id=click_id)
        with self._lock:
            self.captures.append(capture)
        self.save()
        return capture

    # Called by the window's "Delete selected" buttons. Removes the record
    # and the picture file. Results already computed from this capture stay
    # in self.parameters until the next calibration.
    def delete_capture(self, capture_id: str):
        with self._lock:
            capture_to_delete = None
            for capture in self.captures:
                if capture.id == capture_id:
                    capture_to_delete = capture
            if capture_to_delete is None:
                return
            self.captures.remove(capture_to_delete)
        try:
            (self.data_dir / capture_to_delete.image_path).unlink()   # delete file
        except OSError:
            pass                    # already gone: nothing to do
        self.save()

    # ── intrinsic calibration ───────────────────────────────────────────────

    # Which perspective cameras have enough pictures. Panoramas are not listed
    # at all (they have no intrinsics). Used by the window for the button,
    # its tooltip and the confirmation dialog.
    def intrinsic_plan(self) -> CalibrationPlan:
        cameras_used = []
        cameras_skipped = []
        for camera in self.cameras:
            if camera.is_panorama:
                continue
            count = self.intrinsic_picture_count(camera.camera_id)
            if count >= MIN_INTRINSIC_PICTURES:
                cameras_used.append((camera.name, f"{count} pictures"))
            else:
                reason = f"{count} of {MIN_INTRINSIC_PICTURES} pictures needed"
                cameras_skipped.append((camera.name, reason))
        return CalibrationPlan(cameras_used, cameras_skipped)

    # Run in the window's worker thread after confirmation. Calibrates each
    # eligible camera separately; an error in one camera is recorded and the
    # others continue. Results are stored in self.parameters and saved.
    # Returns {camera_id: intrinsics dict or {"error": text}} for the window.
    def calibrate_intrinsics(self) -> dict[str, dict]:
        """Calibrates every perspective camera that has enough pictures."""
        results = {}
        for camera in self.cameras:
            if camera.is_panorama:
                continue
            if self.intrinsic_picture_count(camera.camera_id) < MIN_INTRINSIC_PICTURES:
                continue
            try:
                intrinsics = self._calibrate_camera_intrinsics(camera)
            except Exception as error:
                results[camera.camera_id] = {"error": str(error)}
                continue
            results[camera.camera_id] = intrinsics
            with self._lock:
                # setdefault: the camera's entry, created empty if missing.
                # Existing extrinsics in it are kept.
                camera_parameters = self.parameters.setdefault(camera.camera_id, {})
                camera_parameters["name"] = camera.name
                camera_parameters["projection"] = camera.projection
                camera_parameters["intrinsics"] = intrinsics
        self.save()
        return results

    # Intrinsic calibration of one camera with OpenCV.
    def _calibrate_camera_intrinsics(self, camera) -> dict:
        captures = []
        for capture in self.captures:
            if capture.mode == "intrinsic" and capture.camera_id == camera.camera_id:
                captures.append(capture)

        # only use the most common resolution
        # (all pictures given to calibrateCamera must have the same size;
        # max(set(sizes), key=sizes.count) = the size that appears most often)
        sizes = [capture.image_size_px for capture in captures]
        image_size = max(set(sizes), key=sizes.count)
        same_size_captures = []
        for capture in captures:
            if capture.image_size_px == image_size:
                same_size_captures.append(capture)
        captures = same_size_captures

        # One entry per picture: the known board positions (the same for every
        # picture) and the detected pixels. An intrinsic capture always holds
        # exactly one detection, hence detections[0].
        board_points_per_picture = []
        corners_per_picture = []
        for capture in captures:
            board_points_per_picture.append(self.board.board_points())
            corners = capture.detections[0].corner_pixels
            corners_per_picture.append(corners.reshape(-1, 1, 2).astype(np.float32))

        # calibrateCamera finds the camera matrix and distortion that best
        # explain all pictures at once, plus the board pose in each picture
        # (rotation_vectors, translation_vectors). None, None = no starting
        # guess. CALIB_ZERO_TANGENT_DIST forces p1 = p2 = 0, like the MATLAB
        # code. The "\" continues the statement on the next line.
        rms_error_px, camera_matrix, distortion, rotation_vectors, translation_vectors = \
            cv2.calibrateCamera(board_points_per_picture, corners_per_picture,
                                tuple(image_size), None, None,
                                flags=cv2.CALIB_ZERO_TANGENT_DIST)

        # Error of each picture: project the board with the solved parameters
        # and measure the distance to the detected corners. A picture with a
        # much larger error than the others is a bad one to delete.
        rms_error_per_picture = {}
        for index, capture in enumerate(captures):
            projected, _ = cv2.projectPoints(
                board_points_per_picture[index], rotation_vectors[index],
                translation_vectors[index], camera_matrix, distortion)
            differences = projected - corners_per_picture[index]
            # shape (N, 1, 2): sum over the last axis = squared distance
            squared_distances = np.sum(differences ** 2, axis=2)
            rms_error_per_picture[capture.id] = float(np.sqrt(np.mean(squared_distances)))

        # Camera matrix for the image once its distortion is removed.
        # alpha 0 = crop so that no black border appears.
        undistorted_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
            camera_matrix, distortion, tuple(image_size), 0, tuple(image_size))

        # The "intrinsics" entry of calibration.json (README section 6).
        return {
            "image_size_px": list(image_size),
            "camera_matrix": camera_matrix.tolist(),
            "distortion_coefficients": distortion.ravel().tolist(),
            "distortion_order": "k1, k2, p1, p2, k3",
            "undistorted_camera_matrix": undistorted_camera_matrix.tolist(),
            "focal_length_px": [float(camera_matrix[0, 0]),
                                float(camera_matrix[1, 1])],
            "principal_point_px": [float(camera_matrix[0, 2]),
                                   float(camera_matrix[1, 2])],
            "rms_error_px": float(rms_error_px),
            "rms_error_per_picture_px": rms_error_per_picture,
            "picture_count": len(captures),
            "calibrated_at": _now_text(),
        }

    # ── extrinsic calibration ───────────────────────────────────────────────

    # The saved intrinsics of a perspective camera, adapted to the size of
    # the picture being used. Returns None if there are none, or if the
    # picture has another shape (another width/height ratio means the image
    # is cropped differently, so the matrix cannot simply be scaled).
    def _intrinsics_for(self, camera, image_size
                        ) -> tuple[np.ndarray, np.ndarray] | None:
        """(camera matrix, distortion) scaled to image_size, or None."""
        intrinsics = self.parameters.get(camera.camera_id, {}).get("intrinsics")
        if not intrinsics or "camera_matrix" not in intrinsics:
            return None
        camera_matrix = np.array(intrinsics["camera_matrix"], np.float64)
        distortion = np.array(intrinsics["distortion_coefficients"], np.float64)

        calibrated_width, calibrated_height = intrinsics["image_size_px"]
        width, height = image_size
        if (width, height) == (calibrated_width, calibrated_height):
            return camera_matrix, distortion
        # Another resolution with the same shape: scale the matrix.
        # (e.g. intrinsics from 4K pictures used on a 1080p picture: focal
        # length and principal point are all halved.)
        same_shape = abs(width / height - calibrated_width / calibrated_height) < 1e-3
        if not same_shape:
            return None
        scale = width / calibrated_width
        camera_matrix = camera_matrix.copy()
        # Row 0 holds fx and cx, row 1 holds fy and cy; row 2 is (0, 0, 1)
        # and must stay unchanged. Distortion does not depend on resolution.
        camera_matrix[0] = camera_matrix[0] * scale
        camera_matrix[1] = camera_matrix[1] * scale
        return camera_matrix, distortion

    # The extrinsic captures of one camera that contain a detection.
    def _extrinsic_captures(self, camera) -> list[Capture]:
        captures = []
        for capture in self.captures:
            if capture.mode != "extrinsic":
                continue
            if capture.camera_id != camera.camera_id:
                continue
            if capture.detections:
                captures.append(capture)
        return captures

    # Which cameras can get extrinsics: they need at least one capture and,
    # for perspective cameras, intrinsics matching the capture's resolution.
    def extrinsic_plan(self) -> CalibrationPlan:
        cameras_used = []
        cameras_skipped = []
        for camera in self.cameras:
            captures = self._extrinsic_captures(camera)
            if not captures:
                cameras_skipped.append((camera.name, "pattern not seen in any capture"))
                continue
            if not camera.is_panorama:
                if self._intrinsics_for(camera, captures[0].image_size_px) is None:
                    reason = "no intrinsic calibration for this resolution"
                    cameras_skipped.append((camera.name, reason))
                    continue
            cameras_used.append((camera.name, f"{len(captures)} capture(s)"))
        return CalibrationPlan(cameras_used, cameras_skipped)

    # Run in the window's worker thread after confirmation. Same structure as
    # calibrate_intrinsics. A perspective camera without matching intrinsics
    # gives None below and is left out of the results.
    def calibrate_extrinsics(self) -> dict[str, dict]:
        results = {}
        for camera in self.cameras:
            captures = self._extrinsic_captures(camera)
            if not captures:
                continue
            try:
                extrinsics = self._calibrate_camera_extrinsics(camera, captures)
            except Exception as error:
                results[camera.camera_id] = {"error": str(error)}
                continue
            if extrinsics is None:
                continue
            results[camera.camera_id] = extrinsics
            with self._lock:
                camera_parameters = self.parameters.setdefault(camera.camera_id, {})
                camera_parameters["name"] = camera.name
                camera_parameters["projection"] = camera.projection
                camera_parameters["extrinsics"] = extrinsics
        self.save()
        return results

    # Saved corner pixels of one detection -> rays. Perspective cameras need
    # their intrinsics for that; None if they are missing.
    def _rays_for_detection(self, camera, capture: Capture,
                            detection: Detection) -> np.ndarray | None:
        camera_matrix = None
        distortion = None
        if not camera.is_panorama:
            intrinsics = self._intrinsics_for(camera, capture.image_size_px)
            if intrinsics is None:
                return None
            camera_matrix, distortion = intrinsics
        return frame_pixels_to_rays(detection.corner_pixels, camera.projection,
                                    detection.eye, capture.image_size_px,
                                    camera_matrix, distortion)

    # Extrinsic calibration of one camera.
    # All its captures are solved TOGETHER (more points = more accurate),
    # which is only valid if the board did not move between them. Each
    # capture is then also solved ALONE to check that.
    def _calibrate_camera_extrinsics(self, camera, captures) -> dict | None:
        board_points = self.board.board_points()
        # Stacked lists: the i-th block of board points goes with the i-th
        # block of rays. For the Suometry each capture adds two blocks (one
        # per eye), both paired with the same board points.
        all_board_points = []
        all_rays = []
        points_per_capture = []     # (capture id, board points, rays)
        for capture in captures:
            capture_board_points = []
            capture_rays = []
            for detection in capture.detections:
                rays = self._rays_for_detection(camera, capture, detection)
                if rays is None:
                    return None                 # missing intrinsics
                capture_board_points.append(board_points)
                capture_rays.append(rays)
            all_board_points.extend(capture_board_points)
            all_rays.extend(capture_rays)
            # vstack: puts the blocks on top of each other into one array.
            points_per_capture.append((capture.id,
                                       np.vstack(capture_board_points),
                                       np.vstack(capture_rays)))

        rotation_board_to_camera, translation_board_to_camera, rms_error_rad = \
            solve_pose(np.vstack(all_board_points), np.vstack(all_rays))
        # Inverting the pose: the transpose of a rotation is its inverse, and
        # the camera centre (point 0 of the camera frame) is at -R.T @ t in
        # the board frame.
        rotation_camera_to_board = rotation_board_to_camera.T
        camera_position = -rotation_camera_to_board @ translation_board_to_camera

        # Did the board move between captures? Solve each capture alone.
        position_per_capture = {}
        for capture_id, capture_board_points, capture_rays in points_per_capture:
            try:
                rotation, translation, _ = solve_pose(capture_board_points,
                                                      capture_rays)
            except ValueError:
                continue
            position = -rotation.T @ translation
            position_per_capture[capture_id] = position.tolist()

        # Largest distance between one capture's position and the average
        # position. Near 0 if the board stayed still.
        disagreement = 0.0
        if len(position_per_capture) > 1:
            positions = np.array(list(position_per_capture.values()))
            mean_position = positions.mean(axis=0)
            distances = np.linalg.norm(positions - mean_position, axis=1)
            disagreement = float(np.max(distances))

        # convert the angular error to pixels for easier reading
        # Panorama: the width covers 2*pi radians. Perspective: about fx
        # pixels per radian near the image centre (an approximation).
        if camera.is_panorama:
            panorama_width = captures[0].image_size_px[0]
            pixels_per_radian = panorama_width / (2 * np.pi)
        else:
            camera_matrix, _ = self._intrinsics_for(camera, captures[0].image_size_px)
            pixels_per_radian = float(camera_matrix[0, 0])

        point_count = 0
        for rays in all_rays:
            point_count += len(rays)
        eyes_used = set()                   # set: each eye name only once
        for capture in captures:
            for detection in capture.detections:
                eyes_used.add(detection.eye)

        # The "extrinsics" entry of calibration.json (README section 6).
        extrinsics = {
            "rotation_board_to_camera": rotation_board_to_camera.tolist(),
            "translation_board_to_camera_m": translation_board_to_camera.tolist(),
            "rotation_camera_to_board": rotation_camera_to_board.tolist(),
            "camera_position_m": camera_position.tolist(),
            "distance_to_board_m": float(np.linalg.norm(camera_position)),
            "rms_error_deg": float(np.degrees(rms_error_rad)),
            "rms_error_px": float(rms_error_rad * pixels_per_radian),
            "point_count": point_count,
            "capture_ids": [capture.id for capture in captures],
            "eyes_used": sorted(eyes_used),
            "camera_position_per_capture_m": position_per_capture,
            "capture_disagreement_m": disagreement,
            "calibrated_at": _now_text(),
        }
        if disagreement > DISAGREEMENT_WARNING_M:
            centimetres = round(disagreement * 100, 1)
            extrinsics["warning"] = (f"captures disagree by {centimetres} cm: "
                                     "the board probably moved between captures")
        return extrinsics
