# ══════════════════════════════════════════════════════════════════════════════
# ANNOTATED COPY of calibration/pattern.py – documentation only, not imported.
#
# Job of this file: describe the physical checkerboard (PatternSpec), find its
# inner corners in an image (detect_fast, detect_precise) and draw them (draw).
#
# Used by: parameter_engine.py (detection and board points),
#          calibration_window.py (builds a PatternSpec from the spinboxes).
# Uses:    OpenCV only. Knows nothing about cameras, files or threads.
#
# See README.md, section 5 "PatternSpec", for why the class exists.
# ══════════════════════════════════════════════════════════════════════════════
"""
pattern.py – Checkerboard definition and detection.

Board frame convention (same as OpenCV and the old MATLAB code):
  origin = first inner corner,
  X along a row of `cols` corners,
  Y along a column of `rows` corners,
  Z pointing into the board.
  Units: metres.
"""

# dataclass writes __init__, __repr__ and __eq__ for us from the field list.
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PatternSpec:
    # Number of INNER corners (where four squares meet), not of squares.
    # 11 x 7 inner corners = a board of 12 x 8 squares.
    cols: int = 11            # inner corners per row
    rows: int = 7             # inner corners per column
    square_mm: float = 148.0  # side of one square

    # (cols, rows): the "pattern size" argument OpenCV's detector expects.
    @property
    def size(self) -> tuple[int, int]:
        return (self.cols, self.rows)

    # How many corners a complete detection must contain (77 for 11 x 7).
    @property
    def corner_count(self) -> int:
        return self.cols * self.rows

    # Real position of every corner on the board, in metres, in the board
    # frame. The board is flat, so Z is always 0.
    # The order (row by row, left to right inside a row) is the same order
    # in which findChessboardCornersSB returns the detected corners, so
    # board_points()[i] and detected_corners[i] are the same physical corner.
    # Calibration relies on this pairing.
    def board_points(self) -> np.ndarray:
        """Position of every inner corner on the board, (N, 3), in metres."""
        square_m = self.square_mm / 1000.0          # millimetres -> metres
        board_points = np.zeros((self.corner_count, 3), np.float32)
        index = 0
        for row in range(self.rows):
            for col in range(self.cols):
                board_points[index, 0] = col * square_m   # X
                board_points[index, 1] = row * square_m   # Y (Z stays 0)
                index += 1
        return board_points

    # Used by ParameterFindingEngine.save() for the "pattern" JSON entry.
    def to_dict(self) -> dict:
        return {"cols": self.cols, "rows": self.rows,
                "square_mm": self.square_mm}

    # Used by ParameterFindingEngine.load(). A missing entry or missing keys
    # fall back to the default board, so an old or partial file still loads.
    @classmethod
    def from_dict(cls, values: dict | None) -> "PatternSpec":
        if not values:
            return cls()
        return cls(cols=int(values.get("cols", 11)),
                   rows=int(values.get("rows", 7)),
                   square_mm=float(values.get("square_mm", 148.0)))


# The detectors work on grey images. Frames from the streams are colour
# (BGR, OpenCV's channel order); an image that is already grey (2 dimensions)
# is returned unchanged.
def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


# Called on every detection result before it is returned.
# Why: an 11 x 7 board looks the same when turned upside down, so the
# detector may number the corners from either end. If two cameras numbered
# them differently, they would disagree on where the board origin is and
# their positions would not be comparable.
# Rule used: the first corner must be higher in the image (smaller y) than
# the last one; otherwise the list is reversed.
def _put_origin_on_top(corners: np.ndarray) -> np.ndarray:
    """Removes the 180° ordering ambiguity of a symmetric board.

    With an odd x odd number of inner corners (e.g. 11 x 7), the detector
    can return the corners starting from either end. To get the same board
    origin in every camera, we keep the order whose first corner is higher
    in the image than the last one. This assumes the cameras are roughly
    upright and the board is on a wall.
    """
    # OpenCV versions return either (N, 2) or (N, 1, 2); force (N, 1, 2),
    # the shape the other OpenCV functions expect.
    corners = np.asarray(corners, np.float32).reshape(-1, 1, 2)
    first_corner_y = corners[0, 0, 1]
    last_corner_y = corners[-1, 0, 1]
    if first_corner_y > last_corner_y:
        # [::-1] reverses the list; copy() makes it a normal (contiguous)
        # array again, which OpenCV requires.
        corners = corners[::-1].copy()
    return corners


# Live detection: called many times per second by the engine's background
# check and selected-view check, on reduced images (720 or 960 px).
# Only NORMALIZE_IMAGE is used (evens out the brightness first); the slower
# accuracy options are left for capture time.
# KNOWN ISSUE: at steep angles (more than about 60-70°) the far squares are
# too thin and the board is not found (README, known issue 6).
def detect_fast(image: np.ndarray, board: PatternSpec) -> np.ndarray | None:
    """Fast detection used for the live status.

    Returns the corners as an (N, 1, 2) array, or None if not found.
    """
    gray = _to_gray(image)
    # findChessboardCornersSB is OpenCV's newer, more robust detector
    # ("SB" = sector based). found is True only if the whole board was found.
    found, corners = cv2.findChessboardCornersSB(
        gray, board.size, cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found or corners is None:
        return None
    # Safety: a partial result must never be paired with board_points().
    if len(corners) != board.corner_count:
        return None
    return _put_origin_on_top(corners)


# Capture-time detection: called once per picture, on full-resolution
# images, by capture_intrinsic() and _detect_pattern_precisely().
# Slower but gives sub-pixel corner positions, which is what calibration
# accuracy depends on.
def detect_precise(image: np.ndarray, board: PatternSpec) -> np.ndarray | None:
    """Accurate detection used when a picture is captured.

    If the accurate detector fails (e.g. motion blur), the fast detector is
    used and its corners are refined with cornerSubPix.
    """
    gray = _to_gray(image)
    # EXHAUSTIVE: tries harder to find the board.
    # ACCURACY:   refines the corner positions more.
    # The "|" combines the option flags into one number.
    accurate_flags = (cv2.CALIB_CB_NORMALIZE_IMAGE
                      | cv2.CALIB_CB_EXHAUSTIVE
                      | cv2.CALIB_CB_ACCURACY)
    found, corners = cv2.findChessboardCornersSB(gray, board.size,
                                                 accurate_flags)
    if found and corners is not None and len(corners) == board.corner_count:
        return _put_origin_on_top(corners)

    # Plan B: the fast detector sometimes succeeds where the accurate one
    # fails. Its corners are then refined by cornerSubPix, which moves each
    # corner to the exact meeting point of the squares inside a small
    # search window.
    rough_corners = detect_fast(gray, board)
    if rough_corners is None:
        return None
    refined_corners = rough_corners.copy()
    # Stop refining a corner after 40 iterations or once it moves by less
    # than 0.01 px.
    stop_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    # (7, 7): half-size of the search window around each corner, in pixels.
    # (-1, -1): no dead zone in the middle of the window.
    # cornerSubPix modifies refined_corners in place.
    cv2.cornerSubPix(gray, refined_corners, (7, 7), (-1, -1), stop_criteria)
    return _put_origin_on_top(refined_corners)


# Used by ParameterFindingEngine.render_preview() to draw on the preview.
# Modifies the image in place and also returns it.
def draw(image: np.ndarray, board: PatternSpec,
         corners: np.ndarray | None) -> np.ndarray:
    """Draws the corners, the board outline and the origin (red dot)."""
    if corners is None:
        return image
    # OpenCV's standard drawing: coloured corners joined row by row.
    # True = the board was fully found.
    cv2.drawChessboardCorners(image, board.size, corners, True)

    # Rearrange the flat list of corners into a grid [row][col] to pick
    # the four outer corners.
    corner_grid = corners.reshape(board.rows, board.cols, 2)
    top_left = corner_grid[0, 0]
    top_right = corner_grid[0, -1]
    bottom_right = corner_grid[-1, -1]
    bottom_left = corner_grid[-1, 0]
    # polylines needs integer pixel positions.
    outline = np.array([top_left, top_right, bottom_right, bottom_left],
                       np.int32)
    # Colours are (blue, green, red) in OpenCV.
    green = (80, 220, 80)
    red = (0, 0, 255)
    # True = closed outline; 3 = line thickness; LINE_AA = smooth lines.
    cv2.polylines(image, [outline], True, green, 3, cv2.LINE_AA)

    # The first corner is the board origin (after _put_origin_on_top):
    # shown as a filled red dot of radius 9 (thickness -1 = filled).
    origin = (int(top_left[0]), int(top_left[1]))
    cv2.circle(image, origin, 9, red, -1, cv2.LINE_AA)
    return image
