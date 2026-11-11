"""
pattern.py – Checkerboard definition and detection.

Board frame convention (same as OpenCV and the old MATLAB code):
  origin = first inner corner,
  X along a row of `cols` corners,
  Y along a column of `rows` corners,
  Z pointing into the board.
  Units: metres.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PatternSpec:
    cols: int = 11            # inner corners per row
    rows: int = 7             # inner corners per column
    square_mm: float = 148.0  # side of one square

    @property
    def size(self) -> tuple[int, int]:
        return (self.cols, self.rows)

    @property
    def corner_count(self) -> int:
        return self.cols * self.rows

    def board_points(self) -> np.ndarray:
        """Position of every inner corner on the board, (N, 3), in metres."""
        square_m = self.square_mm / 1000.0
        board_points = np.zeros((self.corner_count, 3), np.float32)
        index = 0
        for row in range(self.rows):
            for col in range(self.cols):
                board_points[index, 0] = col * square_m
                board_points[index, 1] = row * square_m
                index += 1
        return board_points

    def to_dict(self) -> dict:
        return {"cols": self.cols, "rows": self.rows,
                "square_mm": self.square_mm}

    @classmethod
    def from_dict(cls, values: dict | None) -> "PatternSpec":
        if not values:
            return cls()
        return cls(cols=int(values.get("cols", 11)),
                   rows=int(values.get("rows", 7)),
                   square_mm=float(values.get("square_mm", 148.0)))


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def _put_origin_on_top(corners: np.ndarray) -> np.ndarray:
    """Removes the 180° ordering ambiguity of a symmetric board.

    With an odd x odd number of inner corners (e.g. 11 x 7), the detector
    can return the corners starting from either end. To get the same board
    origin in every camera, we keep the order whose first corner is higher
    in the image than the last one. This assumes the cameras are roughly
    upright and the board is on a wall.
    """
    corners = np.asarray(corners, np.float32).reshape(-1, 1, 2)
    first_corner_y = corners[0, 0, 1]
    last_corner_y = corners[-1, 0, 1]
    if first_corner_y > last_corner_y:
        corners = corners[::-1].copy()
    return corners


def detect_fast(image: np.ndarray, board: PatternSpec) -> np.ndarray | None:
    """Fast detection used for the live status.

    Returns the corners as an (N, 1, 2) array, or None if not found.
    """
    gray = _to_gray(image)
    found, corners = cv2.findChessboardCornersSB(
        gray, board.size, cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found or corners is None:
        return None
    if len(corners) != board.corner_count:
        return None
    return _put_origin_on_top(corners)


def detect_precise(image: np.ndarray, board: PatternSpec) -> np.ndarray | None:
    """Accurate detection used when a picture is captured.

    If the accurate detector fails (e.g. motion blur), the fast detector is
    used and its corners are refined with cornerSubPix.
    """
    gray = _to_gray(image)
    accurate_flags = (cv2.CALIB_CB_NORMALIZE_IMAGE
                      | cv2.CALIB_CB_EXHAUSTIVE
                      | cv2.CALIB_CB_ACCURACY)
    found, corners = cv2.findChessboardCornersSB(gray, board.size,
                                                 accurate_flags)
    if found and corners is not None and len(corners) == board.corner_count:
        return _put_origin_on_top(corners)

    rough_corners = detect_fast(gray, board)
    if rough_corners is None:
        return None
    refined_corners = rough_corners.copy()
    stop_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    cv2.cornerSubPix(gray, refined_corners, (7, 7), (-1, -1), stop_criteria)
    return _put_origin_on_top(refined_corners)


def draw(image: np.ndarray, board: PatternSpec,
         corners: np.ndarray | None) -> np.ndarray:
    """Draws the corners, the board outline and the origin (red dot)."""
    if corners is None:
        return image
    cv2.drawChessboardCorners(image, board.size, corners, True)

    corner_grid = corners.reshape(board.rows, board.cols, 2)
    top_left = corner_grid[0, 0]
    top_right = corner_grid[0, -1]
    bottom_right = corner_grid[-1, -1]
    bottom_left = corner_grid[-1, 0]
    outline = np.array([top_left, top_right, bottom_right, bottom_left],
                       np.int32)
    green = (80, 220, 80)
    red = (0, 0, 255)
    cv2.polylines(image, [outline], True, green, 3, cv2.LINE_AA)

    origin = (int(top_left[0]), int(top_left[1]))
    cv2.circle(image, origin, 9, red, -1, cv2.LINE_AA)
    return image
