"""
intrinsics_profile.py – one perspective camera's lens profile (block 0):
lens_profiles/<camera_id>.json, referenced by the camera's config "lens_profile".

Three ways to make one:
  * "checkerboard"   – CheckerboardIntrinsicsCalibrator (accurate, ~0.5 %, with distortion);
  * "manual"         – values typed in (e.g. from a previous calibration);
  * "field_of_view"  – from a spec-sheet field of view: fx = (W/2) / tan(HFOV/2), square
                       pixels, centred principal point, NO distortion. Approximate (spec
                       FOVs are rounded: a few % of focal error) and only valid at the zoom
                       the FOV was given for.

Conventions: fx, fy, cx, cy in pixels of `resolution`, principal point in the pixel-centre
convention (pixel i spans [i, i+1], centre i+0.5; a centred principal point is W/2).
OpenCV uses integer pixel centres: `camera_matrix_opencv()` subtracts 0.5.
Distortion = OpenCV's (k1, k2, p1, p2, k3).
The profile describes frames as the app stores them (after the config flip).
"""
from __future__ import annotations

import datetime
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from shared.camera_settings import APP_FOLDER, CameraSettings

PROFILE_FOLDER_NAME = "lens_profiles"
FOV_KINDS = ("horizontal", "vertical", "diagonal")


@dataclass
class CameraIntrinsicsProfile:
    camera_id: str
    resolution: tuple[int, int]                  # (W, H) the values are for
    fx: float
    fy: float
    cx: float                                    # pixel-centre convention (centred = W/2)
    cy: float
    distortion: list[float]                      # k1, k2, p1, p2, k3
    source: str                                  # "checkerboard" | "manual" | "field_of_view"
    rms_px: float | None = None                  # checkerboard: reprojection error
    n_pictures: int = 0
    per_picture_rms_px: dict[str, float] = field(default_factory=dict)
    board: dict | None = None                    # checkerboard: cols, rows, square_mm
    field_of_view: dict | None = None            # field_of_view: {"degrees": .., "kind": ..}
    note: str = ""                               # e.g. "zoom 1x, focus fixed"
    created: str = field(default_factory=lambda: datetime.datetime.now().isoformat(timespec="seconds"))

    # ── files ───────────────────────────────────────────────────────────────

    @classmethod
    def load(cls, path: Path) -> "CameraIntrinsicsProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["resolution"] = tuple(data["resolution"])
        return cls(**data)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        data["resolution"] = list(self.resolution)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    # ── use ─────────────────────────────────────────────────────────────────

    def camera_matrix_opencv(self) -> np.ndarray:
        """3×3 K with OpenCV's integer-pixel-centre principal point."""
        return np.array([[self.fx, 0.0, self.cx - 0.5],
                         [0.0, self.fy, self.cy - 0.5],
                         [0.0, 0.0, 1.0]])

    def distortion_array(self) -> np.ndarray:
        return np.asarray(list(self.distortion) + [0.0] * (5 - len(self.distortion)), np.float64)[:5]

    @property
    def has_distortion(self) -> bool:
        return any(abs(v) > 0 for v in self.distortion)

    def scaled_to(self, resolution: tuple[int, int]) -> "CameraIntrinsicsProfile | None":
        """Same lens at another resolution of the same aspect ratio (NDI 'lowest' bandwidth);
        None when the aspect ratio differs (a crop: the values would be wrong)."""
        width, height = resolution
        own_width, own_height = self.resolution
        if (width, height) == (own_width, own_height):
            return self
        if abs(width / height - own_width / own_height) > 1e-3:
            return None
        scale = width / own_width
        scaled = CameraIntrinsicsProfile(**{**asdict(self), "resolution": (width, height)})
        scaled.fx, scaled.fy, scaled.cx, scaled.cy = self.fx * scale, self.fy * scale, self.cx * scale, self.cy * scale
        return scaled

    def field_of_view_deg(self) -> dict[str, float]:
        """Horizontal / vertical / diagonal field of view implied by the values (ignoring distortion)."""
        width, height = self.resolution
        return {"horizontal": math.degrees(2 * math.atan(width / 2 / self.fx)),
                "vertical": math.degrees(2 * math.atan(height / 2 / self.fy)),
                "diagonal": math.degrees(2 * math.atan(math.hypot(width / 2 / self.fx, height / 2 / self.fy)))}


def profile_path_for(camera_id: str, app_folder: Path = APP_FOLDER) -> Path:
    return app_folder / PROFILE_FOLDER_NAME / f"{camera_id}.json"


def load_lens_profile(settings: CameraSettings) -> CameraIntrinsicsProfile | None:
    """The camera's configured profile, or None (none configured, or the file is missing)."""
    path = settings.lens_profile_path
    if path is None or not Path(path).is_file():
        return None
    return CameraIntrinsicsProfile.load(path)


def profile_from_checkerboard_result(camera_id: str, result: dict, board: dict, note: str = ""
                                     ) -> CameraIntrinsicsProfile:
    """From checkerboard_detection.calibrate_perspective_intrinsics (OpenCV convention → +0.5)."""
    K = np.asarray(result["K"], np.float64)
    return CameraIntrinsicsProfile(
        camera_id=camera_id, resolution=tuple(result["image_size"]),
        fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]) + 0.5, cy=float(K[1, 2]) + 0.5,
        distortion=[float(v) for v in result["dist"]][:5], source="checkerboard",
        rms_px=float(result["rms_px"]), n_pictures=int(result["n_pictures"]),
        per_picture_rms_px=dict(result["per_picture_rms_px"]), board=board, note=note)


def profile_from_field_of_view(camera_id: str, resolution: tuple[int, int], fov_deg: float,
                               fov_kind: str = "horizontal", note: str = "") -> CameraIntrinsicsProfile:
    """Square pixels, centred principal point, no distortion. fov_kind: horizontal | vertical | diagonal."""
    if fov_kind not in FOV_KINDS:
        raise ValueError(f"fov_kind must be one of {FOV_KINDS}, got {fov_kind!r}")
    if not 0 < fov_deg < 180:
        raise ValueError(f"field of view must be between 0 and 180 degrees, got {fov_deg}")
    width, height = resolution
    half_extent = {"horizontal": width / 2, "vertical": height / 2,
                   "diagonal": math.hypot(width, height) / 2}[fov_kind]
    focal = half_extent / math.tan(math.radians(fov_deg) / 2)
    return CameraIntrinsicsProfile(
        camera_id=camera_id, resolution=(width, height), fx=focal, fy=focal, cx=width / 2, cy=height / 2,
        distortion=[0.0] * 5, source="field_of_view",
        field_of_view={"degrees": float(fov_deg), "kind": fov_kind}, note=note)


def check_intrinsics_profile(profile: CameraIntrinsicsProfile,
                             expected_resolution: tuple[int, int] | None = None) -> list[str]:
    """Sanity checks. Warnings only: nothing here blocks saving or using the profile."""
    warnings: list[str] = []
    width, height = profile.resolution
    if profile.fx <= 0 or profile.fy <= 0:
        return [f"focal length must be positive (fx={profile.fx:.1f}, fy={profile.fy:.1f})"]
    if abs(profile.fx / profile.fy - 1) > 0.02:
        warnings.append(f"fx and fy differ by {abs(profile.fx / profile.fy - 1) * 100:.1f} % (expected < 2 % "
                        "for square pixels): poor board coverage or wrong values?")
    offset_x, offset_y = abs(profile.cx - width / 2) / width, abs(profile.cy - height / 2) / height
    if max(offset_x, offset_y) > 0.05:
        warnings.append(f"principal point ({profile.cx:.0f}, {profile.cy:.0f}) is {max(offset_x, offset_y) * 100:.0f} % "
                        f"of the image away from the centre ({width / 2:.0f}, {height / 2:.0f})")
    if profile.source == "checkerboard":
        if profile.rms_px is not None and profile.rms_px > 1.0:
            warnings.append(f"reprojection error {profile.rms_px:.2f} px is high (good < 0.5 px): "
                            "delete blurred pictures and solve again")
        if profile.n_pictures < 10:
            warnings.append(f"only {profile.n_pictures} pictures (use at least 10, ideally 15-25)")
        if profile.per_picture_rms_px:
            values = np.array(list(profile.per_picture_rms_px.values()))
            outliers = [pid for pid, v in profile.per_picture_rms_px.items()
                        if v > max(3 * float(np.median(values)), 1.0)]
            if outliers:
                warnings.append(f"pictures with a much larger error than the others: {', '.join(outliers)}")
        fold = _distortion_fold_fraction(profile)
        if fold is not None:
            warnings.append(f"the distortion model folds back at {fold * 100:.0f} % of the way to the image corner: "
                            "it is unreliable there (add pictures with the board near the corners)")
    if profile.source == "field_of_view":
        warnings.append("approximate: computed from a field of view (no distortion, centred principal point); "
                        "only valid at the zoom that field of view is for")
    if expected_resolution and tuple(expected_resolution) != tuple(profile.resolution):
        if profile.scaled_to(tuple(expected_resolution)) is None:
            warnings.append(f"profile is for {width}x{height} but the camera streams "
                            f"{expected_resolution[0]}x{expected_resolution[1]} with another aspect ratio: it cannot be used")
        else:
            warnings.append(f"profile is for {width}x{height}; it will be rescaled to "
                            f"{expected_resolution[0]}x{expected_resolution[1]}")
    return warnings


def _distortion_fold_fraction(profile: CameraIntrinsicsProfile) -> float | None:
    """Where (fraction of the centre→corner distance) the radial distortion stops growing, or None."""
    k1, k2, _, _, k3 = profile.distortion_array()
    width, height = profile.resolution
    corner_radius = math.hypot(width / 2 / profile.fx, height / 2 / profile.fy)
    radii = np.linspace(0, corner_radius, 200)
    distorted = radii * (1 + k1 * radii ** 2 + k2 * radii ** 4 + k3 * radii ** 6)
    growing = np.diff(distorted) > 0
    if growing.all():
        return None
    return float(radii[int(np.argmin(growing))] / corner_radius)
