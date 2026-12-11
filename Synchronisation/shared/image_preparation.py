"""
image_preparation.py – turning one stored camera frame into what a model (or TMIV) gets.

`CameraImagePreparer.prepare(frame_bgr, target)` returns the image, a validity mask and a
record of every geometric change, so any pixel of the output can be mapped back to the
source frame (and the other way):

  1. eye crop (stereo Suometry: the "top" or "bottom" half, as stored after the flip);
  2. validity mask, at source resolution:
       - static mask (user-painted once, optional; white = valid);
       - burned-in timestamp box (Ottica, config "timestamp_box");
       - black bands on panoramas: whole rows at the top or bottom edge that are almost
         entirely pure black (the Suometry pole, the black band seen in Insta_3), plus the
         black pixels touching them. Other black areas are NOT masked: the lab's black
         ceiling and switched-off screens are real surfaces (checked on Insta stills
         2026-12-10; masking every black region hid 15–25 % of the image);
  3. optional symmetric crop to the model's aspect ratio (VGGT);
  4. resize to the model size (or the Suometry eye stretched ×2 to a 2:1 panorama).

The preparer never flips: frames are stored already flipped by the app (config `flip`).
With a lens profile (perspective cameras, block 0), the frame and its mask are undistorted
first, keeping the same size and the same fx, fy, cx, cy (new camera matrix = the
profile's): rays are then `geometry.unproject_perspective` with the profile values.
Pixels with no source after undistortion are invalid (the corners, for a pincushion lens;
a barrel lens keeps every output pixel and loses its outermost content instead).

Pixel conventions: `PixelCentres` (u, v) floats, pixel i spans [i, i+1] with its centre
at i + 0.5; `PixelIndices` (column, row) ints. With that convention the mapping between
output and source is a plain scale + offset.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from shared.camera_settings import APP_FOLDER, CameraSettings

PixelCentres = np.ndarray   # (N, 2) float64 (u, v), pixel centre at i + 0.5
PixelIndices = np.ndarray   # (N, 2) int (column, row)

BLACK_MAX_VALUE = 2           # a pixel is "black" when all its channels are <= this
BLACK_ROW_FRACTION = 0.98     # a row belongs to a black band when this share of it is black
BLACK_BORDER_ROWS_FRACTION = 0.01   # the ragged border of a band reaches this share of the height beyond it

_RESIZE_METHODS = {"area": cv2.INTER_AREA, "cubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR}


@dataclass(frozen=True)
class PreparationTarget:
    kind: str                                  # "full_resolution" | "model_input"
    model_size: tuple[int, int] | None         # (W, H) of the model input
    crop_to_aspect: bool                       # crop symmetrically to the model's aspect (VGGT)
    stretch_eye_to_2_1: bool                   # Suometry for DAP / PanoVGGT: eye height ×2
    resize_method: str = "area"                # "area" (PanoVGGT, VGGT) | "cubic" (DAP, the tested path)


FULL_RESOLUTION = PreparationTarget("full_resolution", None, False, False)


@dataclass
class ImagePreparationRecord:
    camera_id: str
    source_size: tuple[int, int]               # (W, H) of the stored frame
    eye_rows: tuple[int, int] | None           # [first, last+1) rows of the chosen eye in the stored (flipped) frame
    crop_box: tuple[int, int, int, int]        # (x0, y0, x1, y1) of the source frame that was used, pixel edges
    output_size: tuple[int, int]               # (W, H) of the prepared image
    scale_x: float                             # source pixels per output pixel
    scale_y: float
    undistorted: bool
    notes: list[str] = field(default_factory=list)   # warnings (size mismatch, lens profile not applied, ...)

    def output_to_source_pixel(self, uv: PixelCentres) -> PixelCentres:
        uv = np.asarray(uv, np.float64).reshape(-1, 2)
        return np.stack([self.crop_box[0] + uv[:, 0] * self.scale_x,
                         self.crop_box[1] + uv[:, 1] * self.scale_y], axis=1)

    def source_to_output_pixel(self, uv: PixelCentres) -> PixelCentres:
        uv = np.asarray(uv, np.float64).reshape(-1, 2)
        return np.stack([(uv[:, 0] - self.crop_box[0]) / self.scale_x,
                         (uv[:, 1] - self.crop_box[1]) / self.scale_y], axis=1)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ImagePreparationRecord":
        return cls(camera_id=d["camera_id"], source_size=tuple(d["source_size"]),
                   eye_rows=tuple(d["eye_rows"]) if d.get("eye_rows") else None,
                   crop_box=tuple(d["crop_box"]), output_size=tuple(d["output_size"]),
                   scale_x=float(d["scale_x"]), scale_y=float(d["scale_y"]),
                   undistorted=bool(d["undistorted"]), notes=list(d.get("notes", [])))


@dataclass
class PreparedImage:
    image_bgr: np.ndarray       # (H, W, 3) uint8
    valid_mask: np.ndarray      # (H, W) bool, indexed by PixelIndices
    record: ImagePreparationRecord


class CameraImagePreparer:
    def __init__(self, settings: CameraSettings, static_mask: np.ndarray | None = None,
                 lens_profile=None):
        """lens_profile: intrinsics.intrinsics_profile.CameraIntrinsicsProfile or None
        (duck-typed here so `shared` does not import `intrinsics`)."""
        self.settings = settings
        self.static_mask = static_mask
        self.lens_profile = lens_profile
        self._undistortion_maps: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def prepare(self, frame_bgr: np.ndarray, target: PreparationTarget) -> PreparedImage:
        notes: list[str] = []
        source_height, source_width = frame_bgr.shape[:2]
        if self.settings.resolution and tuple(self.settings.resolution) != (source_width, source_height):
            notes.append(f"frame is {source_width}x{source_height}, config resolution is "
                         f"{self.settings.resolution[0]}x{self.settings.resolution[1]}")
        eye_rows = self._eye_rows(source_height)
        valid = self._source_valid_mask(frame_bgr, eye_rows, notes)
        frame_bgr, valid, undistorted = self._undistort(frame_bgr, valid, notes)

        region_top, region_bottom = eye_rows or (0, source_height)
        stretch = 2.0 if (target.stretch_eye_to_2_1 and eye_rows is not None) else 1.0
        crop_box = self._crop_box(source_width, region_top, region_bottom, stretch, target)
        x0, y0, x1, y1 = crop_box
        crop_width, crop_height = x1 - x0, y1 - y0
        if target.model_size is not None:
            output_size = (int(target.model_size[0]), int(target.model_size[1]))
        else:
            output_size = (crop_width, int(round(crop_height * stretch)))

        image = frame_bgr[y0:y1, x0:x1]
        mask = valid[y0:y1, x0:x1]
        if (crop_width, crop_height) != output_size:
            method = _RESIZE_METHODS.get(target.resize_method)
            if method is None:
                notes.append(f"unknown resize method {target.resize_method!r}: using 'area'")
                method = cv2.INTER_AREA
            image = cv2.resize(image, output_size, interpolation=method)
            mask = cv2.resize(mask.astype(np.uint8), output_size, interpolation=cv2.INTER_NEAREST) > 0
        else:
            image = image.copy()
            mask = mask.copy()

        record = ImagePreparationRecord(
            camera_id=self.settings.camera_id, source_size=(source_width, source_height),
            eye_rows=eye_rows, crop_box=crop_box, output_size=output_size,
            scale_x=crop_width / output_size[0], scale_y=crop_height / output_size[1],
            undistorted=undistorted, notes=notes)
        return PreparedImage(image, mask, record)

    # ── steps ───────────────────────────────────────────────────────────────

    def _undistort(self, frame_bgr: np.ndarray, valid: np.ndarray, notes: list[str]
                   ) -> tuple[np.ndarray, np.ndarray, bool]:
        if self.lens_profile is None:
            return frame_bgr, valid, False
        if self.settings.is_panorama:
            notes.append("lens profile ignored: panoramas are not undistorted")
            return frame_bgr, valid, False
        height, width = frame_bgr.shape[:2]
        profile = self.lens_profile.scaled_to((width, height))
        if profile is None:
            notes.append(f"lens profile is for {self.lens_profile.resolution[0]}x{self.lens_profile.resolution[1]}, "
                         f"frame is {width}x{height} (other aspect ratio): not undistorted")
            return frame_bgr, valid, False
        map_x, map_y = self.undistortion_maps(width, height)
        image = cv2.remap(frame_bgr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        mask = cv2.remap(valid.astype(np.uint8), map_x, map_y, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        return image, mask, True

    def undistortion_maps(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray] | None:
        """cv2.remap maps (OpenCV pixel convention) that undistort a width×height frame with the
        camera's lens profile, keeping its K; None when there is no usable profile. Block 5
        undistorts the texture with these same maps."""
        if self.lens_profile is None or self.settings.is_panorama:
            return None
        profile = self.lens_profile.scaled_to((width, height))
        if profile is None:
            return None
        if (width, height) not in self._undistortion_maps:
            K = profile.camera_matrix_opencv()
            self._undistortion_maps[(width, height)] = cv2.initUndistortRectifyMap(
                K, profile.distortion_array(), None, K, (width, height), cv2.CV_32FC1)
        return self._undistortion_maps[(width, height)]

    def eye_rows(self, source_height: int) -> tuple[int, int] | None:
        return self._eye_rows(source_height)

    def _eye_rows(self, source_height: int) -> tuple[int, int] | None:
        if self.settings.projection != "equirect_stereo_tb":
            return None
        half = source_height // 2
        return (half, 2 * half) if self.settings.stereo_eye == "bottom" else (0, half)

    def _source_valid_mask(self, frame_bgr: np.ndarray, eye_rows: tuple[int, int] | None,
                           notes: list[str]) -> np.ndarray:
        height, width = frame_bgr.shape[:2]
        valid = np.ones((height, width), bool)
        if self.static_mask is not None:
            static = np.asarray(self.static_mask, bool)
            if static.shape != (height, width):
                notes.append(f"static mask is {static.shape[1]}x{static.shape[0]}, frame is "
                             f"{width}x{height}: resized (nearest)")
                static = cv2.resize(static.astype(np.uint8), (width, height),
                                    interpolation=cv2.INTER_NEAREST) > 0
            valid &= static
        if self.settings.timestamp_box is not None:
            x, y, box_width, box_height = self.settings.timestamp_box
            valid[max(y, 0):y + box_height, max(x, 0):x + box_width] = False
        if self.settings.is_panorama:
            top, bottom = eye_rows or (0, height)
            black = black_band_mask(frame_bgr[top:bottom])
            if black.any():
                notes.append(f"black band masked: {black.mean() * 100:.1f} % of the "
                             f"{'eye' if eye_rows else 'frame'}")
            valid[top:bottom] &= ~black
        return valid

    @staticmethod
    def _crop_box(source_width: int, region_top: int, region_bottom: int, stretch: float,
                  target: PreparationTarget) -> tuple[int, int, int, int]:
        """Symmetric crop of the region to the model aspect (even margins), or the whole region."""
        region_height = region_bottom - region_top
        if not (target.crop_to_aspect and target.model_size):
            return (0, region_top, source_width, region_bottom)
        model_aspect = target.model_size[0] / target.model_size[1]
        if source_width / (region_height * stretch) > model_aspect:       # too wide: crop the sides
            margin = int(round((source_width - region_height * stretch * model_aspect) / 2))
            return (margin, region_top, source_width - margin, region_bottom)
        margin = int(round((region_height - source_width / model_aspect / stretch) / 2))
        return (0, region_top + margin, source_width, region_bottom - margin)


def black_band_mask(image_bgr: np.ndarray) -> np.ndarray:
    """(H, W) bool: black bands at the top or bottom edge of a panorama.

    A band = consecutive rows from the edge in which >= BLACK_ROW_FRACTION of the pixels
    are black. The black pixels connected to a band within BLACK_BORDER_ROWS_FRACTION of
    the height beyond it (its ragged border) are included; further away they are kept, so
    a black ceiling reaching an all-black zenith row is not masked.
    """
    black = image_bgr.max(axis=2) <= BLACK_MAX_VALUE
    black_row = black.mean(axis=1) >= BLACK_ROW_FRACTION
    height = black.shape[0]
    band_rows = np.zeros(height, bool)
    top = 0
    while top < height and black_row[top]:
        band_rows[top] = True
        top += 1
    bottom = height - 1
    while bottom >= top and black_row[bottom]:
        band_rows[bottom] = True
        bottom -= 1
    if not band_rows.any():
        return np.zeros_like(black)
    _, labels = cv2.connectedComponents(black.astype(np.uint8), connectivity=8)
    band_labels = np.unique(labels[band_rows][black[band_rows]])
    band_labels = band_labels[band_labels > 0]
    border_rows = max(1, int(round(height * BLACK_BORDER_ROWS_FRACTION)))
    near_band = np.convolve(band_rows.astype(np.int32), np.ones(2 * border_rows + 1, np.int32), mode="same") > 0
    return np.isin(labels, band_labels) & near_band[:, None]


def read_colour_image(path: Path) -> np.ndarray:
    """BGR uint8 image; works with non-ASCII Windows paths (np.fromfile + cv2.imdecode, rule 8)."""
    data = np.fromfile(str(path), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"not a readable image: {path}")
    return image


def load_static_mask(settings: CameraSettings) -> np.ndarray | None:
    """(H, W) bool at source resolution (white = valid), or None when the camera has none
    or the file is missing (the fingerprint already records a missing file)."""
    path = settings.static_mask_path
    if path is None or not Path(path).is_file():
        return None
    mask = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    return None if mask is None else mask > 127


def save_static_mask(settings: CameraSettings, mask: np.ndarray) -> Path:
    """Writes the mask as a PNG (white = valid) at the camera's static_mask path, or at
    static_masks/<camera_id>.png next to config.json. The config must point to it."""
    path = Path(settings.static_mask_path or APP_FOLDER / "static_masks" / f"{settings.camera_id}.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", np.where(np.asarray(mask, bool), 255, 0).astype(np.uint8))
    if not ok:
        raise ValueError(f"could not encode the static mask for {settings.camera_id}")
    encoded.tofile(str(path))
    return path
