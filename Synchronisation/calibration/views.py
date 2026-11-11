"""
views.py – Projections, virtual views and geometry helpers.

Projections (model attribute "projection" in config.json):
  perspective         classic camera, pinhole + distortion (needs intrinsics)
  equirect            360° equirectangular panorama (stitched Insta360)
  equirect_stereo_tb  stereo panorama, left eye on top, right eye below
                      (Suometry). Both eyes are solved together.

Camera frame convention (all projections): X right, Y down, Z forward.
For a panorama, "forward" is the centre of the image (longitude 0) and
"up" is the top row.

A panorama is never searched directly: the checkerboard is detected in
virtual pinhole crops called "views" (front/right/back/left/up/down).
The detected corners are then mapped back to panorama pixels, and from
there to directions (unit rays).
"""

from dataclasses import dataclass

import cv2
import numpy as np

PERSPECTIVE = "perspective"
EQUIRECT = "equirect"
EQUIRECT_STEREO_TB = "equirect_stereo_tb"
PROJECTIONS = (PERSPECTIVE, EQUIRECT, EQUIRECT_STEREO_TB)

# Views are wider than 90° so they overlap: a board near the edge of one
# view is complete in the next one.
VIEW_FIELD_OF_VIEW_DEG = 120.0


@dataclass(frozen=True)
class View:
    name: str
    yaw_deg: float = 0.0     # positive = to the right
    pitch_deg: float = 0.0   # positive = up


MAIN_VIEW = View("main")
PANORAMA_VIEWS = (
    View("front", yaw_deg=0, pitch_deg=0),
    View("right", yaw_deg=90, pitch_deg=0),
    View("back", yaw_deg=180, pitch_deg=0),
    View("left", yaw_deg=-90, pitch_deg=0),
    View("up", yaw_deg=0, pitch_deg=90),
    View("down", yaw_deg=0, pitch_deg=-90),
)


def normalize_projection(projection: str | None) -> str:
    """Unknown or missing projection -> perspective."""
    if projection in PROJECTIONS:
        return projection
    return PERSPECTIVE


def is_panorama(projection: str) -> bool:
    return projection == EQUIRECT or projection == EQUIRECT_STEREO_TB


def views_for(projection: str) -> tuple[View, ...]:
    if is_panorama(projection):
        return PANORAMA_VIEWS
    return (MAIN_VIEW,)


def view_by_name(projection: str, name: str) -> View:
    """The view with this name, or the first view if the name is unknown."""
    for view in views_for(projection):
        if view.name == name:
            return view
    return views_for(projection)[0]


def eyes_for(projection: str) -> tuple[str, ...]:
    if projection == EQUIRECT_STEREO_TB:
        return ("left", "right")
    return ("mono",)


def eye_rows(projection: str, eye: str, frame_height: int) -> tuple[int, int]:
    """First row and end row (excluded) of the given eye in the frame."""
    if projection != EQUIRECT_STEREO_TB:
        return 0, frame_height
    half_height = frame_height // 2
    if eye == "left":
        return 0, half_height
    return half_height, 2 * half_height


# ── rotations ────────────────────────────────────────────────────────────────

def rotation_about_y(angle_deg: float) -> np.ndarray:
    angle = np.radians(angle_deg)
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    return np.array([[cos_a, 0, sin_a],
                     [0, 1, 0],
                     [-sin_a, 0, cos_a]])


def rotation_about_x(angle_deg: float) -> np.ndarray:
    angle = np.radians(angle_deg)
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    return np.array([[1, 0, 0],
                     [0, cos_a, -sin_a],
                     [0, sin_a, cos_a]])


def view_to_panorama_rotation(view: View) -> np.ndarray:
    """Rotation from the view's camera frame to the panorama frame."""
    return rotation_about_y(view.yaw_deg) @ rotation_about_x(view.pitch_deg)


# ── panorama pixels <-> rays ─────────────────────────────────────────────────

def panorama_pixels_to_rays(pixels: np.ndarray, panorama_width: int,
                            panorama_height: int) -> np.ndarray:
    """(N, 2) pixels of one eye (row 0 = top of that eye) -> (N, 3) rays."""
    column = pixels[:, 0]
    row = pixels[:, 1]
    longitude = (column + 0.5) / panorama_width * 2 * np.pi - np.pi
    latitude = np.pi / 2 - (row + 0.5) / panorama_height * np.pi
    ray_x = np.cos(latitude) * np.sin(longitude)
    ray_y = -np.sin(latitude)
    ray_z = np.cos(latitude) * np.cos(longitude)
    return np.stack([ray_x, ray_y, ray_z], axis=1)


def rays_to_panorama_pixels(rays: np.ndarray, panorama_width: int,
                            panorama_height: int) -> np.ndarray:
    """(..., 3) rays -> (..., 2) pixels of one eye."""
    rays = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    longitude = np.arctan2(rays[..., 0], rays[..., 2])
    latitude = np.arcsin(np.clip(-rays[..., 1], -1, 1))
    column = (longitude + np.pi) / (2 * np.pi) * panorama_width - 0.5
    row = (np.pi / 2 - latitude) / np.pi * panorama_height - 0.5
    return np.stack([column, row], axis=-1)


# ── rendering a view ─────────────────────────────────────────────────────────

@dataclass
class ViewGeometry:
    """How the pixels of a rendered view relate to the original frame."""
    projection: str
    eye: str
    view_size_px: int = 0
    # perspective camera: view pixel = frame pixel * scale
    scale: float = 1.0
    # panorama: virtual pinhole camera looking in the view's direction
    rotation_view_to_panorama: np.ndarray | None = None
    focal_px: float = 0.0
    centre_px: float = 0.0
    panorama_width: int = 0
    panorama_height: int = 0
    eye_first_row: int = 0

    def view_pixels_to_frame_pixels(self, view_pixels: np.ndarray) -> np.ndarray:
        """(N, 2) pixels of the view -> (N, 2) pixels of the original frame."""
        view_pixels = np.asarray(view_pixels, np.float64).reshape(-1, 2)
        if self.rotation_view_to_panorama is None:
            return view_pixels / self.scale

        x = (view_pixels[:, 0] - self.centre_px) / self.focal_px
        y = (view_pixels[:, 1] - self.centre_px) / self.focal_px
        z = np.ones(len(view_pixels))
        rays_in_view = np.column_stack([x, y, z])
        rays_in_panorama = rays_in_view @ self.rotation_view_to_panorama.T

        frame_pixels = rays_to_panorama_pixels(
            rays_in_panorama, self.panorama_width, self.panorama_height)
        frame_pixels[:, 0] = frame_pixels[:, 0] % self.panorama_width
        frame_pixels[:, 1] = frame_pixels[:, 1] + self.eye_first_row
        return frame_pixels


@dataclass
class _RemapTable:
    """Precomputed pixel lookup used by cv2.remap to render one view."""
    map_x: np.ndarray
    map_y: np.ndarray
    rotation_view_to_panorama: np.ndarray
    focal_px: float
    centre_px: float
    view_size_px: int


class ViewRenderer:
    """Renders views of frames. Lookup tables are cached per geometry."""

    def __init__(self, field_of_view_deg: float = VIEW_FIELD_OF_VIEW_DEG):
        self.field_of_view_deg = field_of_view_deg
        self._table_cache: dict = {}

    def render(self, frame: np.ndarray, projection: str, view: View,
               eye: str = "mono", max_side: int | None = None
               ) -> tuple[np.ndarray, ViewGeometry]:
        """Returns the image of the view and its geometry.

        max_side limits the size of the result (None = full resolution).
        """
        frame_height, frame_width = frame.shape[:2]

        if not is_panorama(projection):
            return self._render_perspective(frame, projection, eye, max_side)

        eye_first_row, eye_end_row = eye_rows(projection, eye, frame_height)
        eye_height = eye_end_row - eye_first_row

        cache_key = (frame_width, eye_height, view, max_side,
                     self.field_of_view_deg)
        table = self._table_cache.get(cache_key)
        if table is None:
            table = self._build_remap_table(frame_width, eye_height, view,
                                            max_side)
            if len(self._table_cache) > 64:
                self._table_cache.clear()
            self._table_cache[cache_key] = table

        eye_image = frame[eye_first_row:eye_end_row]
        view_image = cv2.remap(eye_image, table.map_x, table.map_y,
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        geometry = ViewGeometry(
            projection=projection,
            eye=eye,
            view_size_px=table.view_size_px,
            rotation_view_to_panorama=table.rotation_view_to_panorama,
            focal_px=table.focal_px,
            centre_px=table.centre_px,
            panorama_width=frame_width,
            panorama_height=eye_height,
            eye_first_row=eye_first_row,
        )
        return view_image, geometry

    @staticmethod
    def _render_perspective(frame, projection, eye, max_side):
        frame_height, frame_width = frame.shape[:2]
        longest_side = max(frame_width, frame_height)
        scale = 1.0
        image = frame
        if max_side and longest_side > max_side:
            scale = max_side / longest_side
            new_size = (round(frame_width * scale), round(frame_height * scale))
            image = cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)
        geometry = ViewGeometry(projection=projection, eye=eye,
                                view_size_px=max(image.shape[:2]), scale=scale)
        return image, geometry

    def _build_remap_table(self, panorama_width, panorama_height, view,
                           max_side) -> _RemapTable:
        tan_half_fov = np.tan(np.radians(self.field_of_view_deg) / 2)
        # same number of pixels per degree as the panorama
        focal_px = panorama_width / (2 * np.pi)
        view_size_px = int(round(2 * focal_px * tan_half_fov))
        if max_side and view_size_px > max_side:
            view_size_px = max_side
            focal_px = view_size_px / (2 * tan_half_fov)
        centre_px = (view_size_px - 1) / 2.0
        rotation = view_to_panorama_rotation(view)

        columns, rows = np.meshgrid(np.arange(view_size_px),
                                    np.arange(view_size_px))
        x = (columns - centre_px) / focal_px
        y = (rows - centre_px) / focal_px
        z = np.ones_like(x, dtype=float)
        rays_in_view = np.stack([x, y, z], axis=-1)
        rays_in_panorama = rays_in_view @ rotation.T

        panorama_pixels = rays_to_panorama_pixels(
            rays_in_panorama, panorama_width, panorama_height).astype(np.float32)
        map_x, map_y = cv2.convertMaps(panorama_pixels[..., 0],
                                       panorama_pixels[..., 1], cv2.CV_16SC2)
        return _RemapTable(map_x, map_y, rotation, focal_px, centre_px,
                           view_size_px)


# ── frame pixels -> rays ─────────────────────────────────────────────────────

def frame_pixels_to_rays(frame_pixels: np.ndarray, projection: str, eye: str,
                         frame_size: tuple[int, int],
                         camera_matrix: np.ndarray | None = None,
                         distortion_coefficients: np.ndarray | None = None
                         ) -> np.ndarray:
    """(N, 2) pixels of the saved frame -> (N, 3) unit rays, camera frame.

    A perspective camera needs its intrinsics (camera matrix + distortion).
    """
    frame_pixels = np.asarray(frame_pixels, np.float64).reshape(-1, 2)
    frame_width, frame_height = frame_size

    if is_panorama(projection):
        eye_first_row, eye_end_row = eye_rows(projection, eye, frame_height)
        pixels_in_eye = frame_pixels.copy()
        pixels_in_eye[:, 1] = pixels_in_eye[:, 1] - eye_first_row
        return panorama_pixels_to_rays(pixels_in_eye, frame_width,
                                       eye_end_row - eye_first_row)

    if camera_matrix is None:
        raise ValueError("perspective camera needs intrinsics")
    undistorted = cv2.undistortPoints(frame_pixels.reshape(-1, 1, 2),
                                      camera_matrix, distortion_coefficients)
    undistorted = undistorted.reshape(-1, 2)
    rays = np.column_stack([undistorted, np.ones(len(undistorted))])
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


# ── pose from rays ───────────────────────────────────────────────────────────

def rotation_that_points_z_at(direction: np.ndarray) -> np.ndarray:
    """Rotation that turns `direction` into the +Z axis."""
    new_z = direction / np.linalg.norm(direction)
    if abs(new_z[1]) < 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    else:
        helper = np.array([1.0, 0.0, 0.0])
    new_x = np.cross(helper, new_z)
    new_x = new_x / np.linalg.norm(new_x)
    new_y = np.cross(new_z, new_x)
    return np.vstack([new_x, new_y, new_z])


def solve_pose(board_points: np.ndarray, rays: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray, float]:
    """Board pose from board corner positions and the rays that see them.

    Works for any camera with a single centre (pinhole after undistortion,
    or panorama). The rays are first turned so that their average points
    along Z, which makes them usable by cv2.solvePnP as normalized pixels.

    Returns (rotation_board_to_camera, translation_board_to_camera,
    rms_error_rad) so that  point_in_camera = rotation @ point_on_board
    + translation.
    """
    board_points = np.asarray(board_points, np.float64).reshape(-1, 3)
    rays = np.asarray(rays, np.float64).reshape(-1, 3)

    rotation_to_mean_direction = rotation_that_points_z_at(rays.mean(axis=0))
    turned_rays = rays @ rotation_to_mean_direction.T
    if np.any(turned_rays[:, 2] < 0.15):
        raise ValueError("pattern spans too wide an angle")
    normalized_pixels = turned_rays[:, :2] / turned_rays[:, 2:3]
    normalized_pixels = normalized_pixels.reshape(-1, 1, 2)
    points_3d = board_points.reshape(-1, 1, 3)
    identity_matrix = np.eye(3)

    found, rotation_vector, translation_vector = cv2.solvePnP(
        points_3d, normalized_pixels, identity_matrix, None,
        flags=cv2.SOLVEPNP_IPPE)
    if not found:
        found, rotation_vector, translation_vector = cv2.solvePnP(
            points_3d, normalized_pixels, identity_matrix, None,
            flags=cv2.SOLVEPNP_ITERATIVE)
    if not found:
        raise ValueError("solvePnP failed")
    rotation_vector, translation_vector = cv2.solvePnPRefineLM(
        points_3d, normalized_pixels, identity_matrix, None,
        rotation_vector, translation_vector)

    # back from the turned frame to the camera frame
    rotation_in_turned_frame, _ = cv2.Rodrigues(rotation_vector)
    rotation_board_to_camera = rotation_to_mean_direction.T @ rotation_in_turned_frame
    translation_board_to_camera = (rotation_to_mean_direction.T
                                   @ translation_vector.reshape(3))

    # error = angle between each observed ray and the predicted one
    predicted = board_points @ rotation_board_to_camera.T + translation_board_to_camera
    predicted = predicted / np.linalg.norm(predicted, axis=1, keepdims=True)
    cosines = np.clip(np.sum(predicted * rays, axis=1), -1, 1)
    angle_errors = np.arccos(cosines)
    rms_error_rad = float(np.sqrt(np.mean(angle_errors ** 2)))
    return rotation_board_to_camera, translation_board_to_camera, rms_error_rad
