"""
camera_settings.py – one camera's settings from config.json, keyed by camera_id.

Every block (recorder, pose calibration, depth, TMIV export) reads cameras
through `CameraSettings`, never by display name or list order.

`preparation_fingerprint()` changes whenever something that changes the
pixels changes (projection, resolution, flip, eye, latitude range, NDI
bandwidth, lens profile file, static mask file, burned-in timestamp box). Recordings and the rig store
it, so a later block can warn when they no longer match.

Missing or odd config values never raise: they get a default and a message
in the `warnings` list (validations warn, they never block).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

CameraId = str

PROJECTIONS = ("perspective", "equirect", "equirect_stereo_tb")
STEREO_EYES = ("top", "bottom")

# Folder that holds config.json; relative paths in the config start here.
APP_FOLDER = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class CameraSettings:
    camera_id: CameraId
    name: str
    model: str
    protocol: str                          # "rtsp" | "ndi"
    projection: str                        # "perspective" | "equirect" | "equirect_stereo_tb"
    resolution: tuple[int, int] | None     # expected (W, H) of the stream; None = unknown
    flip: bool                             # rotate 180° on receive (applied before anything is stored)
    stereo_eye: str | None                 # "top" | "bottom", as stored after the flip; stereo cameras only
    lat_top_deg: float | None              # vertical coverage of the (chosen eye of the) panorama
    lat_bottom_deg: float | None
    ndi_bandwidth: str | None              # "highest" | "lowest" ("lowest" can lower the resolution)
    lens_profile_path: Path | None
    static_mask_path: Path | None          # static_masks/<camera_id>.png at source resolution, white = valid
    # Burned-in clock to mask (per model, config "timestamp_box"): (x, y, width, height) in source pixel indices.
    timestamp_box: tuple[int, int, int, int] | None = None

    @property
    def is_panorama(self) -> bool:
        return self.projection.startswith("equirect")

    def preparation_fingerprint(self) -> str:
        """Short hash of everything that changes the prepared pixels."""
        fields = {
            "projection": self.projection,
            "resolution": list(self.resolution) if self.resolution else None,
            "flip": self.flip,
            "stereo_eye": self.stereo_eye,
            "lat_top_deg": self.lat_top_deg,
            "lat_bottom_deg": self.lat_bottom_deg,
            "ndi_bandwidth": self.ndi_bandwidth,
            "lens_profile": _file_hash(self.lens_profile_path),
            "static_mask": _file_hash(self.static_mask_path),
        }
        if self.timestamp_box is not None:     # only when set, so fingerprints of cameras without one don't change
            fields["timestamp_box"] = list(self.timestamp_box)
        text = json.dumps(fields, sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_camera_settings(config: dict, warnings: list[str] | None = None,
                         app_folder: Path = APP_FOLDER) -> dict[CameraId, CameraSettings]:
    """Every camera in config["cameras"] (enabled or not) → CameraSettings by camera_id.

    Problems are appended to `warnings` (if given) and replaced by defaults.
    """
    if warnings is None:
        warnings = []
    models = {model.get("name"): model for model in config.get("models", [])}
    settings: dict[CameraId, CameraSettings] = {}

    for camera in config.get("cameras", []):
        camera_id = camera.get("id")
        if not camera_id:
            warnings.append(f"camera {camera.get('name', '?')!r} has no id: skipped")
            continue
        if camera_id in settings:
            warnings.append(f"camera id {camera_id!r} appears twice: the later entry is used")

        model_name = camera.get("model", "")
        model = models.get(model_name)
        if model is None:
            warnings.append(f"{camera_id}: model {model_name!r} not found in config models")
            model = {}

        projection = model.get("projection") or "perspective"
        if projection not in PROJECTIONS:
            warnings.append(f"{camera_id}: unknown projection {projection!r}, using 'perspective'")
            projection = "perspective"

        settings[camera_id] = CameraSettings(
            camera_id=camera_id,
            name=camera.get("name", camera_id),
            model=model_name,
            protocol=camera.get("protocol", ""),
            projection=projection,
            resolution=_read_resolution(model.get("resolution"), camera_id, warnings),
            flip=camera.get("flip") in (True, "True", "true"),
            stereo_eye=_read_stereo_eye(camera, projection, warnings),
            lat_top_deg=_read_latitude(camera, "lat_top_deg", projection, 90.0, warnings),
            lat_bottom_deg=_read_latitude(camera, "lat_bottom_deg", projection, -90.0, warnings),
            ndi_bandwidth=(model.get("bandwidth") or None) if camera.get("protocol") == "ndi" else None,
            lens_profile_path=_read_path(camera.get("lens_profile"), app_folder),
            static_mask_path=_read_path(camera.get("static_mask"), app_folder),
            timestamp_box=_read_timestamp_box(model.get("timestamp_box"), camera_id, warnings),
        )
    return settings


def _read_resolution(value, camera_id: str, warnings: list[str]) -> tuple[int, int] | None:
    if value is None:
        return None
    try:
        width, height = int(value[0]), int(value[1])
    except (TypeError, ValueError, IndexError):
        warnings.append(f"{camera_id}: model resolution {value!r} is not [W, H]: treated as unknown")
        return None
    return (width, height)


def _read_timestamp_box(value, camera_id: str, warnings: list[str]) -> tuple[int, int, int, int] | None:
    if value is None:
        return None
    try:
        x, y, width, height = (int(v) for v in value)
    except (TypeError, ValueError):
        warnings.append(f"{camera_id}: model timestamp_box {value!r} is not [x, y, width, height]: ignored")
        return None
    if width <= 0 or height <= 0:
        warnings.append(f"{camera_id}: model timestamp_box {value!r} has no area: ignored")
        return None
    return (x, y, width, height)


def _read_stereo_eye(camera: dict, projection: str, warnings: list[str]) -> str | None:
    eye = camera.get("stereo_eye")
    if projection != "equirect_stereo_tb":
        return None
    if eye not in STEREO_EYES:
        warnings.append(f"{camera['id']}: stereo camera without a valid stereo_eye ({eye!r}): using 'top'")
        return "top"
    return eye


def _read_latitude(camera: dict, key: str, projection: str, default: float,
                   warnings: list[str]) -> float | None:
    if not projection.startswith("equirect"):
        return None
    value = camera.get(key)
    if value is None:
        warnings.append(f"{camera['id']}: {key} missing: using {default:+.0f}")
        return default
    return float(value)


def _read_path(value, app_folder: Path) -> Path | None:
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else app_folder / path


def _file_hash(path: Path | None) -> str | None:
    """Content hash of a file that changes pixels; 'missing' if the config names a file that is not there."""
    if path is None:
        return None
    if not path.is_file():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
