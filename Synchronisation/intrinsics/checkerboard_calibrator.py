"""
checkerboard_calibrator.py – lens calibration of one perspective camera from pictures of
a checkerboard (block 0). No Qt: the intrinsics tool window drives it.

How to take good pictures (shown in the tool too):
  * hold the board at different distances and TILT it (30–45° left/right/up/down): a board
    always facing the camera square-on cannot separate focal length from distance;
  * cover the whole image, especially the corners (that is where distortion shows);
  * keep it still when capturing (blur raises the error); 15–25 pictures is plenty.

The board size in mm does not change the lens values (it only scales the board poses);
the number of inner corners must match the board.
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from intrinsics.checkerboard_detection import MIN_INTRINSIC_PICTURES, calibrate_perspective_intrinsics
from intrinsics.checkerboard_pattern import PatternSpec, detect_precise
from intrinsics.intrinsics_profile import CameraIntrinsicsProfile, profile_from_checkerboard_result
from shared.camera_settings import CameraSettings
from shared.image_preparation import read_colour_image

COVERAGE_GRID = (6, 4)          # columns × rows of image cells for the coverage map


@dataclass
class CheckerboardView:
    picture_id: str
    corner_pixels: np.ndarray        # (N, 2) OpenCV corner positions (integer-centre convention)
    image_size: tuple[int, int]      # (W, H)
    image_path: Path | None = None   # where the picture is saved, if it is


class CheckerboardIntrinsicsCalibrator:
    def __init__(self, settings: CameraSettings, pattern: PatternSpec):
        self.settings = settings
        self.pattern = pattern
        self.views: list[CheckerboardView] = []

    # ── collecting pictures ─────────────────────────────────────────────────

    def add_view(self, frame_bgr: np.ndarray, picture_id: str | None = None,
                 image_path: Path | None = None) -> bool:
        """Accurate board detection on one frame; True (and the view is kept) if found."""
        corners = detect_precise(frame_bgr, self.pattern)
        if corners is None:
            return False
        height, width = frame_bgr.shape[:2]
        self.add_detected_corners(corners.reshape(-1, 2), (width, height), picture_id, image_path)
        return True

    def add_detected_corners(self, corner_pixels: np.ndarray, image_size: tuple[int, int],
                             picture_id: str | None = None, image_path: Path | None = None) -> CheckerboardView:
        view = CheckerboardView(picture_id or _new_picture_id(), np.asarray(corner_pixels, np.float64).reshape(-1, 2),
                                (int(image_size[0]), int(image_size[1])), image_path)
        self.views.append(view)
        return view

    def add_image_files(self, paths: list[Path]) -> tuple[list[Path], list[Path]]:
        """Pictures from files (e.g. saved captures). Returns (added, board not found or unreadable)."""
        added, rejected = [], []
        for path in paths:
            try:
                ok = self.add_view(read_colour_image(path), Path(path).stem, Path(path))
            except ValueError:
                ok = False
            (added if ok else rejected).append(Path(path))
        return added, rejected

    def remove_view(self, picture_id: str) -> CheckerboardView | None:
        for view in self.views:
            if view.picture_id == picture_id:
                self.views.remove(view)
                return view
        return None

    # ── feedback ────────────────────────────────────────────────────────────

    def coverage_map(self) -> np.ndarray:
        """(rows, columns) count of pictures whose board touches each image cell."""
        columns, rows = COVERAGE_GRID
        counts = np.zeros((rows, columns), int)
        for view in self.views:
            width, height = view.image_size
            cells = set()
            for u, v in view.corner_pixels:
                cells.add((min(int(v / height * rows), rows - 1), min(int(u / width * columns), columns - 1)))
            for cell in cells:
                counts[cell] += 1
        return counts

    def coverage_fraction(self) -> float:
        return float((self.coverage_map() > 0).mean())

    def advice(self) -> list[str]:
        """Plain-language hints about what pictures are still missing (never blocking)."""
        hints = []
        if len(self.views) < MIN_INTRINSIC_PICTURES:
            hints.append(f"{len(self.views)}/{MIN_INTRINSIC_PICTURES} pictures minimum (15-25 is better)")
        coverage = self.coverage_map()
        if self.views and not (coverage[[0, 0, -1, -1], [0, -1, 0, -1]] > 0).all():
            hints.append("the image corners are not all covered yet: hold the board near each corner")
        if self.views and self.coverage_fraction() < 0.7:
            hints.append(f"only {self.coverage_fraction() * 100:.0f} % of the image is covered")
        sizes = {view.image_size for view in self.views}
        if len(sizes) > 1:
            hints.append(f"pictures of different sizes {sorted(sizes)}: only the most common size is used")
        return hints

    # ── solving ─────────────────────────────────────────────────────────────

    def solve(self, note: str = "") -> tuple[CameraIntrinsicsProfile, float]:
        """Profile (principal point in the i+0.5 convention) + RMS reprojection error in px.
        Uses the pictures of the most common size. Raises ValueError below 3 pictures and
        cv2.error when OpenCV cannot solve."""
        sizes = [view.image_size for view in self.views]
        if len(sizes) < 3:
            raise ValueError(f"at least 3 pictures are needed to solve ({len(sizes)} so far; use 10 or more)")
        size = max(set(sizes), key=sizes.count)
        used = [view for view in self.views if view.image_size == size]
        result = calibrate_perspective_intrinsics([view.corner_pixels for view in used], size, self.pattern,
                                                  picture_ids=[view.picture_id for view in used])
        profile = profile_from_checkerboard_result(self.settings.camera_id, result, self.pattern.to_dict(), note)
        return profile, profile.rms_px


def _new_picture_id() -> str:
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
