# ══════════════════════════════════════════════════════════════════════════════
# ANNOTATED COPY of calibration/views.py – documentation only, not imported.
#
# Job of this file: all the geometry.
#   - the three projections and which views / eyes each one has,
#   - rendering a flat "view" image out of a frame (ViewRenderer),
#   - converting pixels to rays (directions) and back,
#   - solving a camera pose from rays (solve_pose).
#
# Used by: parameter_engine.py (rendering, rays, pose),
#          calibration_window.py (views_for, to fill the view dropdown).
# Uses:    OpenCV and numpy only. No cameras, files or threads.
#
# Conventions used everywhere below (README section 3):
#   camera frame: X right, Y DOWN, Z forward. "Up" is therefore -Y.
#   A ray is a direction vector (x, y, z) from the camera centre.
#   Matrices of points are (N, 3): one point or ray per row.
# ══════════════════════════════════════════════════════════════════════════════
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

# The three values allowed for the "projection" attribute of a camera model
# in config.json (also offered by the settings window dropdown).
PERSPECTIVE = "perspective"
EQUIRECT = "equirect"
EQUIRECT_STEREO_TB = "equirect_stereo_tb"
PROJECTIONS = (PERSPECTIVE, EQUIRECT, EQUIRECT_STEREO_TB)

# Views are wider than 90° so they overlap: a board near the edge of one
# view is complete in the next one.
# (Four horizontal views 90° apart, each 120° wide -> 30° of overlap.)
VIEW_FIELD_OF_VIEW_DEG = 120.0


# frozen=True: a View cannot be modified after creation. That also makes it
# "hashable", so it can be part of the ViewRenderer cache key.
@dataclass(frozen=True)
class View:
    name: str
    yaw_deg: float = 0.0     # positive = to the right
    pitch_deg: float = 0.0   # positive = up


# Perspective cameras have a single "view": the image itself.
MAIN_VIEW = View("main")
# Panoramas: six directions covering the whole sphere. These are directions
# in the stitched panorama, not physical lenses.
PANORAMA_VIEWS = (
    View("front", yaw_deg=0, pitch_deg=0),
    View("right", yaw_deg=90, pitch_deg=0),
    View("back", yaw_deg=180, pitch_deg=0),
    View("left", yaw_deg=-90, pitch_deg=0),
    View("up", yaw_deg=0, pitch_deg=90),
    View("down", yaw_deg=0, pitch_deg=-90),
)


# Called by the engine for every camera. A model without a "projection"
# attribute (or with a typo) is treated as a normal camera, so cameras added
# later keep working.
def normalize_projection(projection: str | None) -> str:
    """Unknown or missing projection -> perspective."""
    if projection in PROJECTIONS:
        return projection
    return PERSPECTIVE


def is_panorama(projection: str) -> bool:
    return projection == EQUIRECT or projection == EQUIRECT_STEREO_TB


# Which views exist for a projection. Used by the engine (what to check)
# and by the window (dropdown entries).
# KNOWN ISSUE: the Suometry gets the same six views as the Insta360, although
# "up" and "down" are probably useless for it (README, known issue 7).
def views_for(projection: str) -> tuple[View, ...]:
    if is_panorama(projection):
        return PANORAMA_VIEWS
    return (MAIN_VIEW,)


# Turns a view name coming from the window or from a saved capture back into
# a View object. Falling back to the first view avoids a crash if a name is
# unknown (e.g. "main" asked for a panorama).
def view_by_name(projection: str, name: str) -> View:
    """The view with this name, or the first view if the name is unknown."""
    for view in views_for(projection):
        if view.name == name:
            return view
    return views_for(projection)[0]


# "mono" for cameras with one image; the Suometry has two eyes.
def eyes_for(projection: str) -> tuple[str, ...]:
    if projection == EQUIRECT_STEREO_TB:
        return ("left", "right")
    return ("mono",)


# Which rows of the frame belong to an eye. For the Suometry, the left eye is
# the top half and the right eye the bottom half. For every other camera the
# whole frame is one "eye".
# The end row is excluded, as in Python slicing: frame[first_row:end_row].
# KNOWN ISSUE: each Suometry eye is then treated as a full panorama covering
# 180° vertically. Not yet checked on a real frame (README, known issue 8).
def eye_rows(projection: str, eye: str, frame_height: int) -> tuple[int, int]:
    """First row and end row (excluded) of the given eye in the frame."""
    if projection != EQUIRECT_STEREO_TB:
        return 0, frame_height
    half_height = frame_height // 2      # // = integer division
    if eye == "left":
        return 0, half_height
    return half_height, 2 * half_height


# ── rotations ────────────────────────────────────────────────────────────────
# A rotation matrix R turns a direction d into R @ d.

# Turning around the vertical (Y) axis = looking left/right (yaw).
# With Y pointing down, a positive angle turns forward (Z) towards right (X):
# rotation_about_y(90) @ (0, 0, 1) = (1, 0, 0).
def rotation_about_y(angle_deg: float) -> np.ndarray:
    angle = np.radians(angle_deg)
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    return np.array([[cos_a, 0, sin_a],
                     [0, 1, 0],
                     [-sin_a, 0, cos_a]])


# Turning around the horizontal (X) axis = looking up/down (pitch).
# A positive angle turns forward (Z) towards up (-Y):
# rotation_about_x(90) @ (0, 0, 1) = (0, -1, 0).
def rotation_about_x(angle_deg: float) -> np.ndarray:
    angle = np.radians(angle_deg)
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    return np.array([[1, 0, 0],
                     [0, cos_a, -sin_a],
                     [0, sin_a, cos_a]])


# Orientation of a view's virtual camera inside the panorama: first tilt up or
# down (pitch), then turn left or right (yaw). The right-most matrix is
# applied first.
def view_to_panorama_rotation(view: View) -> np.ndarray:
    """Rotation from the view's camera frame to the panorama frame."""
    return rotation_about_y(view.yaw_deg) @ rotation_about_x(view.pitch_deg)


# ── panorama pixels <-> rays ─────────────────────────────────────────────────
# In an equirectangular panorama of width W and height H:
#   column 0 .. W  <->  longitude -180° .. +180°  (0° = centre = forward)
#   row    0 .. H  <->  latitude   +90° .. -90°   (top = straight up)

# Used to turn detected corners (panorama pixels) into rays for calibration.
def panorama_pixels_to_rays(pixels: np.ndarray, panorama_width: int,
                            panorama_height: int) -> np.ndarray:
    """(N, 2) pixels of one eye (row 0 = top of that eye) -> (N, 3) rays."""
    column = pixels[:, 0]
    row = pixels[:, 1]
    # "+ 0.5": a pixel's position is its centre, e.g. pixel 0 covers 0..1.
    longitude = (column + 0.5) / panorama_width * 2 * np.pi - np.pi
    latitude = np.pi / 2 - (row + 0.5) / panorama_height * np.pi
    # Standard sphere -> 3D conversion, adapted to X right, Y down, Z forward:
    # longitude turns around the vertical axis, latitude lifts the ray up
    # (up is -Y, hence the minus sign). Each ray has length 1.
    ray_x = np.cos(latitude) * np.sin(longitude)
    ray_y = -np.sin(latitude)
    ray_z = np.cos(latitude) * np.cos(longitude)
    return np.stack([ray_x, ray_y, ray_z], axis=1)


# Exact inverse of the function above. Works on arrays of any shape ending in
# 3 ("..."), which lets _build_remap_table convert a whole image grid at once.
def rays_to_panorama_pixels(rays: np.ndarray, panorama_width: int,
                            panorama_height: int) -> np.ndarray:
    """(..., 3) rays -> (..., 2) pixels of one eye."""
    # Make every ray length 1, so the latitude formula below is valid.
    rays = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    # arctan2(x, z): angle of the ray around the vertical axis, -pi..pi.
    longitude = np.arctan2(rays[..., 0], rays[..., 2])
    # clip protects arcsin from values like 1.0000001 caused by rounding.
    latitude = np.arcsin(np.clip(-rays[..., 1], -1, 1))
    column = (longitude + np.pi) / (2 * np.pi) * panorama_width - 0.5
    row = (np.pi / 2 - latitude) / np.pi * panorama_height - 0.5
    return np.stack([column, row], axis=-1)


# ── rendering a view ─────────────────────────────────────────────────────────

# Returned together with every rendered image (README section 5).
# Only one group of fields is used, depending on the projection:
#   perspective -> scale
#   panorama    -> rotation_view_to_panorama, focal_px, centre_px,
#                  panorama_width, panorama_height, eye_first_row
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

    # Used at capture: the board is found in a view image, but the corners
    # are stored in pixels of the full saved frame.
    def view_pixels_to_frame_pixels(self, view_pixels: np.ndarray) -> np.ndarray:
        """(N, 2) pixels of the view -> (N, 2) pixels of the original frame."""
        view_pixels = np.asarray(view_pixels, np.float64).reshape(-1, 2)
        # Perspective: the view is just a resized frame, undo the resize.
        if self.rotation_view_to_panorama is None:
            return view_pixels / self.scale

        # Panorama, step 1: view pixel -> ray in the view's camera frame.
        # A pinhole camera sees pixel (u, v) in the direction
        # ((u - centre) / focal, (v - centre) / focal, 1).
        x = (view_pixels[:, 0] - self.centre_px) / self.focal_px
        y = (view_pixels[:, 1] - self.centre_px) / self.focal_px
        z = np.ones(len(view_pixels))
        rays_in_view = np.column_stack([x, y, z])
        # Step 2: turn the rays into the panorama frame. With one ray per row,
        # "rays @ R.T" applies R to every ray (same as R @ ray for each one).
        rays_in_panorama = rays_in_view @ self.rotation_view_to_panorama.T

        # Step 3: ray -> pixel of this eye of the panorama.
        frame_pixels = rays_to_panorama_pixels(
            rays_in_panorama, self.panorama_width, self.panorama_height)
        # Columns wrap around (360°): bring them back into 0 .. width.
        frame_pixels[:, 0] = frame_pixels[:, 0] % self.panorama_width
        # Step 4: eye pixel -> full-frame pixel (the right eye of the Suometry
        # starts half-way down the frame).
        frame_pixels[:, 1] = frame_pixels[:, 1] + self.eye_first_row
        return frame_pixels


# Cached result of _build_remap_table (README section 5).
@dataclass
class _RemapTable:
    """Precomputed pixel lookup used by cv2.remap to render one view."""
    map_x: np.ndarray        # for every view pixel: where to read in the panorama
    map_y: np.ndarray        # (OpenCV's packed format, see _build_remap_table)
    rotation_view_to_panorama: np.ndarray
    focal_px: float
    centre_px: float
    view_size_px: int


class ViewRenderer:
    """Renders views of frames. Lookup tables are cached per geometry."""

    def __init__(self, field_of_view_deg: float = VIEW_FIELD_OF_VIEW_DEG):
        self.field_of_view_deg = field_of_view_deg
        # cache key -> _RemapTable (see render)
        self._table_cache: dict = {}

    # Called by the engine for live detection (max_side 720 or 960),
    # the preview (960) and capture (None = full resolution).
    def render(self, frame: np.ndarray, projection: str, view: View,
               eye: str = "mono", max_side: int | None = None
               ) -> tuple[np.ndarray, ViewGeometry]:
        """Returns the image of the view and its geometry.

        max_side limits the size of the result (None = full resolution).
        """
        # shape is (height, width, channels); [:2] keeps the first two.
        frame_height, frame_width = frame.shape[:2]

        if not is_panorama(projection):
            return self._render_perspective(frame, projection, eye, max_side)

        eye_first_row, eye_end_row = eye_rows(projection, eye, frame_height)
        eye_height = eye_end_row - eye_first_row

        # The lookup table depends only on these values, not on the image
        # content, so it is computed once and reused for every frame.
        cache_key = (frame_width, eye_height, view, max_side,
                     self.field_of_view_deg)
        table = self._table_cache.get(cache_key)
        if table is None:
            table = self._build_remap_table(frame_width, eye_height, view,
                                            max_side)
            # Simple memory limit: if many sizes were seen, start over.
            if len(self._table_cache) > 64:
                self._table_cache.clear()
            self._table_cache[cache_key] = table

        eye_image = frame[eye_first_row:eye_end_row]
        # remap builds the view: each view pixel copies the panorama pixel the
        # table points to, blending its 4 neighbours (INTER_LINEAR).
        # BORDER_WRAP: reading past the right edge continues at the left edge,
        # which is correct for a 360° image. (It also wraps top to bottom,
        # which is wrong but harmless: rows never go more than half a pixel
        # outside the image.)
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

    # Perspective camera: the "view" is the frame, only made smaller if it is
    # larger than max_side (keeping its proportions).
    @staticmethod
    def _render_perspective(frame, projection, eye, max_side):
        frame_height, frame_width = frame.shape[:2]
        longest_side = max(frame_width, frame_height)
        scale = 1.0
        image = frame
        if max_side and longest_side > max_side:
            scale = max_side / longest_side
            new_size = (round(frame_width * scale), round(frame_height * scale))
            # INTER_AREA: the recommended method to shrink an image.
            image = cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)
        geometry = ViewGeometry(projection=projection, eye=eye,
                                view_size_px=max(image.shape[:2]), scale=scale)
        return image, geometry

    # Computes, for every pixel of a (square) view image, which panorama pixel
    # it shows. This is the expensive part, hence the cache.
    def _build_remap_table(self, panorama_width, panorama_height, view,
                           max_side) -> _RemapTable:
        # A pinhole camera with focal length f (pixels) and a field of view F
        # has an image width of 2 * f * tan(F / 2).
        tan_half_fov = np.tan(np.radians(self.field_of_view_deg) / 2)
        # same number of pixels per degree as the panorama
        # (the panorama spreads 2*pi radians over its width; a pinhole camera
        # has f pixels per radian near its centre)
        focal_px = panorama_width / (2 * np.pi)
        view_size_px = int(round(2 * focal_px * tan_half_fov))
        # Smaller output asked: shrink the image and the focal length together
        # (same field of view, fewer pixels).
        if max_side and view_size_px > max_side:
            view_size_px = max_side
            focal_px = view_size_px / (2 * tan_half_fov)
        # Middle of the image. With pixels numbered 0 .. n-1, the middle is
        # at (n - 1) / 2.
        centre_px = (view_size_px - 1) / 2.0
        rotation = view_to_panorama_rotation(view)

        # Grid of every pixel position of the view: columns[i, j] = j,
        # rows[i, j] = i.
        columns, rows = np.meshgrid(np.arange(view_size_px),
                                    np.arange(view_size_px))
        # Same pixel -> ray -> panorama pixel steps as in
        # view_pixels_to_frame_pixels, done for the whole grid at once.
        x = (columns - centre_px) / focal_px
        y = (rows - centre_px) / focal_px
        z = np.ones_like(x, dtype=float)
        rays_in_view = np.stack([x, y, z], axis=-1)
        rays_in_panorama = rays_in_view @ rotation.T

        panorama_pixels = rays_to_panorama_pixels(
            rays_in_panorama, panorama_width, panorama_height).astype(np.float32)
        # convertMaps packs the two float maps into OpenCV's fixed-point
        # format (CV_16SC2), which makes every later remap call faster.
        map_x, map_y = cv2.convertMaps(panorama_pixels[..., 0],
                                       panorama_pixels[..., 1], cv2.CV_16SC2)
        return _RemapTable(map_x, map_y, rotation, focal_px, centre_px,
                           view_size_px)


# ── frame pixels -> rays ─────────────────────────────────────────────────────

# Used at extrinsic calibration (engine._rays_for_detection): turns the saved
# corner pixels into rays, whatever the projection. After this step, the pose
# solver does not care what kind of camera it is.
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
        # Full-frame pixel -> pixel inside the eye, then the panorama formula.
        eye_first_row, eye_end_row = eye_rows(projection, eye, frame_height)
        pixels_in_eye = frame_pixels.copy()
        pixels_in_eye[:, 1] = pixels_in_eye[:, 1] - eye_first_row
        return panorama_pixels_to_rays(pixels_in_eye, frame_width,
                                       eye_end_row - eye_first_row)

    if camera_matrix is None:
        raise ValueError("perspective camera needs intrinsics")
    # undistortPoints removes the lens distortion and the camera matrix. It
    # returns "normalized" coordinates (x, y): the point where the ray crosses
    # a plane at distance 1 in front of the camera. The ray is then (x, y, 1).
    undistorted = cv2.undistortPoints(frame_pixels.reshape(-1, 1, 2),
                                      camera_matrix, distortion_coefficients)
    undistorted = undistorted.reshape(-1, 2)
    rays = np.column_stack([undistorted, np.ones(len(undistorted))])
    # Divide every ray by its length, so all rays have length 1.
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


# ── pose from rays ───────────────────────────────────────────────────────────

# Builds a rotation whose rows are three new perpendicular axes, the third
# one being `direction`. Applying it to `direction` gives (0, 0, length):
# the direction now points straight along +Z.
def rotation_that_points_z_at(direction: np.ndarray) -> np.ndarray:
    """Rotation that turns `direction` into the +Z axis."""
    new_z = direction / np.linalg.norm(direction)
    # A second vector not parallel to new_z is needed to build the others.
    # "Down" (Y) is used unless new_z is itself almost vertical.
    if abs(new_z[1]) < 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    else:
        helper = np.array([1.0, 0.0, 0.0])
    # The cross product of two vectors is perpendicular to both.
    new_x = np.cross(helper, new_z)
    new_x = new_x / np.linalg.norm(new_x)
    new_y = np.cross(new_z, new_x)
    return np.vstack([new_x, new_y, new_z])


# Core of the extrinsic calibration (called by
# engine._calibrate_camera_extrinsics, once with all captures together and
# once per capture for the consistency check).
# board_points[i] (metres, board frame) must be the corner seen along rays[i].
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

    # Why turn the rays: solvePnP expects points on an image plane in front
    # of the camera. Panorama rays can point anywhere (sideways, behind), so
    # they are first turned so that the board is straight ahead (+Z). This is
    # like temporarily pointing a virtual camera at the board.
    rotation_to_mean_direction = rotation_that_points_z_at(rays.mean(axis=0))
    turned_rays = rays @ rotation_to_mean_direction.T
    # Every ray must now point clearly forward (z > 0.15, i.e. less than
    # about 81° from the board centre), otherwise the division below explodes.
    if np.any(turned_rays[:, 2] < 0.15):
        raise ValueError("pattern spans too wide an angle")
    # Where each ray crosses the plane z = 1: these are the "pixels" of a
    # camera with focal length 1 and centre (0, 0).
    normalized_pixels = turned_rays[:, :2] / turned_rays[:, 2:3]
    normalized_pixels = normalized_pixels.reshape(-1, 1, 2)
    points_3d = board_points.reshape(-1, 1, 3)
    # Camera matrix of that focal-1, centre-0 camera: the identity matrix.
    # None = no distortion (already removed).
    identity_matrix = np.eye(3)

    # IPPE: solvePnP method made for flat targets like a checkerboard.
    found, rotation_vector, translation_vector = cv2.solvePnP(
        points_3d, normalized_pixels, identity_matrix, None,
        flags=cv2.SOLVEPNP_IPPE)
    # Fallback: OpenCV's general iterative method.
    if not found:
        found, rotation_vector, translation_vector = cv2.solvePnP(
            points_3d, normalized_pixels, identity_matrix, None,
            flags=cv2.SOLVEPNP_ITERATIVE)
    if not found:
        raise ValueError("solvePnP failed")
    # Final polish (Levenberg-Marquardt): small adjustments that minimise the
    # distance between observed and predicted points.
    rotation_vector, translation_vector = cv2.solvePnPRefineLM(
        points_3d, normalized_pixels, identity_matrix, None,
        rotation_vector, translation_vector)

    # back from the turned frame to the camera frame
    # OpenCV gives the rotation as a vector (axis * angle); Rodrigues turns it
    # into a 3 x 3 matrix.
    # The solved pose maps board -> turned frame. Turned = M @ camera, where
    # M = rotation_to_mean_direction, so camera = M.T @ turned
    # (the transpose of a rotation is its inverse).
    rotation_in_turned_frame, _ = cv2.Rodrigues(rotation_vector)
    rotation_board_to_camera = rotation_to_mean_direction.T @ rotation_in_turned_frame
    translation_board_to_camera = (rotation_to_mean_direction.T
                                   @ translation_vector.reshape(3))

    # error = angle between each observed ray and the predicted one
    # Predicted: move each board point into the camera frame with the solved
    # pose, then make it a unit ray.
    predicted = board_points @ rotation_board_to_camera.T + translation_board_to_camera
    predicted = predicted / np.linalg.norm(predicted, axis=1, keepdims=True)
    # For two unit vectors, the dot product is the cosine of the angle
    # between them. sum(a * b, axis=1) = dot product row by row.
    cosines = np.clip(np.sum(predicted * rays, axis=1), -1, 1)
    angle_errors = np.arccos(cosines)
    # Root mean square of the angles, in radians.
    rms_error_rad = float(np.sqrt(np.mean(angle_errors ** 2)))
    return rotation_board_to_camera, translation_board_to_camera, rms_error_rad
