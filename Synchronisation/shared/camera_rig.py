"""
camera_rig.py – rig.json (the output of pose calibration, block 3) and
rig_camera_choices.json next to it.

rig.json is written once by block 3 and never modified afterwards. Which cameras the
later blocks use (e.g. the Suometry, after the leave-one-out test 5.6.3) lives in
rig_camera_choices.json, so the rig itself stays untouched.

File layout: pipeline_plan.md section F §5. World axes: x forward (the reference
camera's heading), y left, z up, metres; camera poses camera_to_world 4×4 with OpenCV
camera axes. Paths are stored relative to rig.json's folder when they are inside it.
"""
from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from shared.image_preparation import ImagePreparationRecord

CameraId = str
RIG_FORMAT_VERSION = 1
CAMERA_CHOICES_FILE_NAME = "rig_camera_choices.json"


@dataclass
class DepthReference:
    estimation_folder: Path; group_name: str           # → the estimate/ npz of the group
    index_in_group: int; depth_kind: str               # "radial" | "planar"
    model_record: ImagePreparationRecord; to_metres: float
    metric_depth_p1: float; metric_depth_p99: float


@dataclass
class CameraRigEntry:
    camera_id: CameraId; name: str; projection: str
    preparation_fingerprint: str
    texture_resolution: tuple[int, int]   # what TMIV gets (Suometry: one eye, W×H/2)
    source_resolution: tuple[int, int]    # the stream frame as stored by the app
    intrinsics: dict | None               # perspective: fx, fy, cx, cy (pixel centres, i+0.5) at texture resolution, source
    lat_range_deg: tuple[float, float] | None   # ERP: (top, bottom)
    camera_to_world: np.ndarray           # (4, 4) metres, OpenCV camera axes
    depth_reference: DepthReference
    valid_mask_path: Path
    calibration_still_path: Path
    source_projection: str = ""           # projection of the stream frame (Suometry: equirect_stereo_tb)
    preparation: dict = field(default_factory=dict)   # flip, stereo_eye, eye_rows, lens_profile (as used)


@dataclass
class CameraRig:
    session_id: str; floor_z: float; reference_camera_id: CameraId
    cameras: list[CameraRigEntry]; alignment: dict
    created: str = field(default_factory=lambda: datetime.datetime.now().isoformat(timespec="seconds"))

    def entry(self, camera_id: CameraId) -> CameraRigEntry:
        for camera in self.cameras:
            if camera.camera_id == camera_id:
                return camera
        raise KeyError(f"camera {camera_id!r} is not in the rig")

    def save(self, path: Path) -> None:
        path = Path(path)
        folder = path.parent
        data = {
            "version": RIG_FORMAT_VERSION,
            "session_id": self.session_id,
            "created": self.created,
            "units": "metres",
            "pixel_convention": "centre at i+0.5",
            "world": {"axes": "x forward, y left, z up",
                      "origin_camera": self.reference_camera_id, "floor_z": self.floor_z},
            "cameras": [_entry_to_dict(camera, folder) for camera in self.cameras],
            "alignment": _to_json_value(self.alignment),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CameraRig":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        world = data["world"]
        return cls(session_id=data["session_id"], floor_z=float(world["floor_z"]),
                   reference_camera_id=world["origin_camera"],
                   cameras=[_entry_from_dict(d, path.parent) for d in data["cameras"]],
                   alignment=data.get("alignment", {}), created=data.get("created", ""))


@dataclass
class CameraChoice:
    included: bool; reason: str; date: str; source: str       # source = "leave-one-out 5.6.3" or "user"


@dataclass
class RigCameraChoices:
    choices: dict[CameraId, CameraChoice] = field(default_factory=dict)

    @staticmethod
    def path_for(rig_path: Path) -> Path:
        return Path(rig_path).parent / CAMERA_CHOICES_FILE_NAME

    @classmethod
    def load(cls, rig_path: Path) -> "RigCameraChoices":
        """Missing file = every camera included."""
        path = cls.path_for(rig_path)
        if not path.is_file():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls({camera_id: CameraChoice(**choice) for camera_id, choice in data.items()})

    def save(self, rig_path: Path) -> None:
        data = {camera_id: vars(choice) for camera_id, choice in self.choices.items()}
        self.path_for(rig_path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def is_included(self, camera_id: CameraId) -> bool:
        choice = self.choices.get(camera_id)
        return True if choice is None else choice.included


# ── JSON helpers ────────────────────────────────────────────────────────────

def _entry_to_dict(camera: CameraRigEntry, folder: Path) -> dict:
    reference = camera.depth_reference
    preparation = dict(camera.preparation)
    preparation["preparation_fingerprint"] = camera.preparation_fingerprint
    preparation["lat_range_deg"] = list(camera.lat_range_deg) if camera.lat_range_deg else None
    d = {
        "camera_id": camera.camera_id, "name": camera.name,
        "projection": camera.projection, "source_projection": camera.source_projection or camera.projection,
        "preparation": _to_json_value(preparation),
        "texture_resolution": list(camera.texture_resolution),
        "source_resolution": list(camera.source_resolution),
        "camera_to_world": np.asarray(camera.camera_to_world, np.float64).tolist(),
        "depth_reference": {
            "estimation_folder": _relative(reference.estimation_folder, folder),
            "group_name": reference.group_name, "index_in_group": reference.index_in_group,
            "depth_kind": reference.depth_kind, "model_record": reference.model_record.to_dict(),
            "to_metres": reference.to_metres,
            "metric_depth_p1": reference.metric_depth_p1, "metric_depth_p99": reference.metric_depth_p99,
        },
        "valid_mask": _relative(camera.valid_mask_path, folder),
        "calibration_still_path": _relative(camera.calibration_still_path, folder),
    }
    if camera.intrinsics is not None:
        d["intrinsics"] = _to_json_value(camera.intrinsics)
    if camera.lat_range_deg is not None:       # TMIV's names, derived from the latitude range
        d["hor_range"] = [-180.0, 180.0]
        d["ver_range"] = [float(camera.lat_range_deg[1]), float(camera.lat_range_deg[0])]
    return d


def _entry_from_dict(d: dict, folder: Path) -> CameraRigEntry:
    preparation = dict(d.get("preparation", {}))
    fingerprint = preparation.pop("preparation_fingerprint", "")
    lat_range = preparation.pop("lat_range_deg", None)
    reference = d["depth_reference"]
    return CameraRigEntry(
        camera_id=d["camera_id"], name=d["name"], projection=d["projection"],
        preparation_fingerprint=fingerprint,
        texture_resolution=tuple(d["texture_resolution"]),
        source_resolution=tuple(d["source_resolution"]),
        intrinsics=d.get("intrinsics"),
        lat_range_deg=tuple(lat_range) if lat_range else None,
        camera_to_world=np.array(d["camera_to_world"], np.float64),
        depth_reference=DepthReference(
            estimation_folder=_absolute(reference["estimation_folder"], folder),
            group_name=reference["group_name"], index_in_group=int(reference["index_in_group"]),
            depth_kind=reference["depth_kind"],
            model_record=ImagePreparationRecord.from_dict(reference["model_record"]),
            to_metres=float(reference["to_metres"]),
            metric_depth_p1=float(reference["metric_depth_p1"]),
            metric_depth_p99=float(reference["metric_depth_p99"])),
        valid_mask_path=_absolute(d["valid_mask"], folder),
        calibration_still_path=_absolute(d["calibration_still_path"], folder),
        source_projection=d.get("source_projection", d["projection"]),
        preparation=preparation,
    )


def _relative(path: Path, folder: Path) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(folder.resolve()).as_posix()
    except ValueError:
        return str(path)


def _absolute(text: str, folder: Path) -> Path:
    path = Path(text)
    return path if path.is_absolute() else folder / path


def _to_json_value(value):
    """numpy arrays / tuples / Paths inside dicts → plain JSON values."""
    if isinstance(value, dict):
        return {str(k): _to_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value
