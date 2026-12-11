"""
estimation_step.py – block 2: camera poses + depth for each group of a captured session.

    panorama group  every equirect camera → PanoVGGT (the reference group)
    ottica group    every perspective camera → VGGT (one group, user 2026-12-09)

Output, in the session's estimate/ folder:
    <group>.npz   camera_to_world (S,4,4) float64 · depth (S,H,W) float32, unfiltered, model grid ·
                  valid (S,H,W) bool · images (S,H,W,3) uint8 RGB · confidence (S,H,W) (VGGT only)
    <group>.json  camera ids (index order), depth kind, per camera: preparation record,
                  intrinsics_model (perspective), intrinsics_full + source, warnings
    estimate.json written LAST (= the step is done): groups, every camera's index, all warnings

Intrinsics of a perspective camera (problem 1 of the phase 2 plan, user 2026-12-10):
  * `intrinsics_model` = VGGT's own, on the model grid. Group points are ALWAYS rebuilt with
    these, because VGGT's depth and poses were computed with them;
  * `intrinsics_full` (for rig.json, depth and TMIV) = the lens profile when the camera has
    one (the frames were then undistorted before VGGT), otherwise VGGT's scaled to the full frame.
Warnings never block (rule 4).
"""
from __future__ import annotations

import dataclasses
import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from intrinsics.intrinsics_profile import load_lens_profile
from models.model_adapters import ModelAdapter, run_model
from models.model_environment import check_model_environment
from pose_calibration.session_folder import PoseCalibrationSessionFolder
from shared.camera_settings import CameraSettings
from shared.external_tool_runner import ExternalToolRunner
from shared.geometry import (depth_to_camera_points, is_rotation_matrix, model_intrinsics_to_full_resolution,
                             transform_points)
from shared.image_preparation import CameraImagePreparer, ImagePreparationRecord, load_static_mask, read_colour_image
from shared.progress import ProgressReporter

PANORAMA_GROUP = "panorama"
OTTICA_GROUP = "ottica"
GROUP_ORDER = (PANORAMA_GROUP, OTTICA_GROUP)
FOCAL_ASPECT_TOLERANCE = 0.02        # fx vs fy (block 2 step 5)
SAME_MODEL_FOCAL_TOLERANCE = 0.10    # cameras of one model, or profile vs VGGT (zoom changed?)
BAD_DEPTH_WARNING_FRACTION = 0.01    # depth <= 0 / non-finite on more than this share of valid pixels
WORK_FOLDER_NAME = "_model_work"
LENS_PROFILE_HOW_TO = (r"to make one: run Synchronisation\lens_calibration\lens_calibration_app.py "
                       r"(checkerboard, or field of view), Save, restart the main app, then redo Estimate")


@dataclass
class GroupEstimation:
    group_name: str
    camera_ids: list[str]
    projections: list[str]
    camera_to_world: np.ndarray              # (S, 4, 4) group units, OpenCV camera axes
    depth: np.ndarray                        # (S, H, W) float32 on the model grid (radial ERP / planar perspective)
    valid: np.ndarray                        # (S, H, W) bool
    images: np.ndarray                       # (S, H, W, 3) uint8 RGB, the model input
    confidence: np.ndarray | None            # (S, H, W) VGGT only
    records: list[ImagePreparationRecord]
    lat_ranges: list[tuple[float, float] | None]
    intrinsics_model: dict[str, dict] = field(default_factory=dict)   # perspective: fx, fy, cx, cy on the model grid
    intrinsics_full: dict[str, dict] = field(default_factory=dict)    # perspective: source-frame fx, fy, cx, cy, source
    warnings: list[str] = field(default_factory=list)

    @property
    def depth_kind(self) -> str:
        return "planar" if self.group_name == OTTICA_GROUP else "radial"

    def index_of(self, camera_id: str) -> int:
        return self.camera_ids.index(camera_id)

    def camera_points(self, index: int) -> np.ndarray:
        """(H, W, 3) points of one camera in its own axes (group units)."""
        projection = self.projections[index]
        intrinsics = self.intrinsics_model.get(self.camera_ids[index])
        return depth_to_camera_points(self.depth[index], projection, intrinsics, self.lat_ranges[index] or (90.0, -90.0))

    def group_points(self, index: int) -> np.ndarray:
        """(H, W, 3) points of one camera in the group's world (group units)."""
        return transform_points(self.camera_points(index), self.camera_to_world[index])

    def save(self, folder: Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {"camera_to_world": self.camera_to_world, "depth": self.depth.astype(np.float32),
                  "valid": self.valid, "images": self.images}
        if self.confidence is not None:
            arrays["confidence"] = self.confidence.astype(np.float32)
        np.savez(folder / f"{self.group_name}.npz", **arrays)
        description = {
            "group_name": self.group_name, "camera_ids": self.camera_ids, "projections": self.projections,
            "depth_kind": self.depth_kind, "lat_ranges": self.lat_ranges,
            "records": [record.to_dict() for record in self.records],
            "intrinsics_model": self.intrinsics_model, "intrinsics_full": self.intrinsics_full,
            "warnings": self.warnings,
        }
        (folder / f"{self.group_name}.json").write_text(json.dumps(description, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path, group_name: str) -> "GroupEstimation":
        folder = Path(folder)
        description = json.loads((folder / f"{group_name}.json").read_text(encoding="utf-8"))
        with np.load(folder / f"{group_name}.npz", allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        return cls(group_name=group_name, camera_ids=list(description["camera_ids"]),
                   projections=list(description["projections"]), camera_to_world=arrays["camera_to_world"],
                   depth=arrays["depth"], valid=arrays["valid"], images=arrays["images"],
                   confidence=arrays.get("confidence"),
                   records=[ImagePreparationRecord.from_dict(r) for r in description["records"]],
                   lat_ranges=[tuple(r) if r else None for r in description["lat_ranges"]],
                   intrinsics_model=description["intrinsics_model"], intrinsics_full=description["intrinsics_full"],
                   warnings=list(description["warnings"]))


def check_group_estimation(estimation: GroupEstimation, settings: dict[str, CameraSettings]) -> list[str]:
    """Block 2 checks: proper rotations, positive depth on valid pixels, fx ≈ fy, same-model focals agree."""
    warnings = []
    for index, camera_id in enumerate(estimation.camera_ids):
        if not is_rotation_matrix(estimation.camera_to_world[index][:3, :3]):
            warnings.append(f"{camera_id}: the estimated rotation is not a proper rotation")
        depth, valid = estimation.depth[index], estimation.valid[index]
        bad = valid & ~(np.isfinite(depth) & (depth > 0))
        if valid.any() and bad.sum() / valid.sum() > BAD_DEPTH_WARNING_FRACTION:
            warnings.append(f"{camera_id}: depth <= 0 or missing on {bad.sum() / valid.sum():.1%} of the valid pixels")
    focal_by_model: dict[str, list[tuple[str, float]]] = {}
    for camera_id, intrinsics in estimation.intrinsics_model.items():
        fx, fy = intrinsics["fx"], intrinsics["fy"]
        if abs(fx - fy) / max(fx, fy) > FOCAL_ASPECT_TOLERANCE:
            warnings.append(f"{camera_id}: VGGT's fx {fx:.1f} and fy {fy:.1f} differ by more than "
                            f"{FOCAL_ASPECT_TOLERANCE:.0%}")
        full = estimation.intrinsics_full.get(camera_id, {})
        model = settings[camera_id].model if camera_id in settings else "?"
        focal_by_model.setdefault(model, []).append((camera_id, full.get("vggt_fx", full.get("fx", fx))))
    for model, focals in focal_by_model.items():
        values = [focal for _, focal in focals]
        if len(values) > 1 and (max(values) - min(values)) / max(values) > SAME_MODEL_FOCAL_TOLERANCE:
            listing = ", ".join(f"{camera_id} {focal:.0f} px" for camera_id, focal in focals)
            warnings.append(f"{model}: VGGT's focal lengths differ by more than {SAME_MODEL_FOCAL_TOLERANCE:.0%} "
                            f"({listing}): a different zoom, or an unreliable VGGT focal; a lens profile per "
                            f"camera avoids relying on it")
    return warnings


class PoseDepthEstimationStep:
    def __init__(self, session: PoseCalibrationSessionFolder, settings: dict[str, CameraSettings],
                 adapters: dict[str, ModelAdapter], runner: ExternalToolRunner):
        self.session = session
        self.settings = settings
        self.adapters = adapters                 # {"panorama": PanoVGGTAdapter, "ottica": VGGTAdapter}
        self.runner = runner

    def cancel(self) -> None:
        self.runner.cancel()

    def camera_groups(self) -> dict[str, list[str]]:
        """Captured cameras that are still in the config, by group (camera id order)."""
        groups = {PANORAMA_GROUP: [], OTTICA_GROUP: []}
        for camera_id in sorted(self.session.captured_camera_ids()):
            if camera_id in self.settings:
                groups[PANORAMA_GROUP if self.settings[camera_id].is_panorama else OTTICA_GROUP].append(camera_id)
        return {name: ids for name, ids in groups.items() if ids}

    def check_session(self) -> list[str]:
        warnings = []
        captured = self.session.read_session_json().get("cameras", {})
        for camera_id, entry in sorted(captured.items()):
            if camera_id not in self.settings:
                warnings.append(f"{camera_id}: captured but no longer in config.json: skipped")
                continue
            if not self.session.frame_path(camera_id).is_file():
                warnings.append(f"{camera_id}: frame file missing: skipped")
            settings = self.settings[camera_id]
            if entry.get("preparation_fingerprint") != settings.preparation_fingerprint():
                captured_profile = Path(entry["lens_profile"]) if entry.get("lens_profile") else None
                if (entry.get("preparation_fingerprint")
                        == dataclasses.replace(settings, lens_profile_path=captured_profile).preparation_fingerprint()):
                    # the frames are stored raw: a new lens profile is applied now, no new capture needed
                    warnings.append(f"{camera_id}: lens profile changed since the capture: the stored frame is "
                                    f"undistorted with the current one (fine if the zoom/focus didn't change)")
                else:
                    warnings.append(f"{camera_id}: the camera's config (flip, eye, masks…) changed since the "
                                    f"capture: consider capturing again")
        for group, adapter in self.adapters.items():
            check = check_model_environment(adapter.environment, adapter.required_files())
            warnings += check.messages
        return warnings

    def estimate_group(self, group_name: str, camera_ids: list[str], progress: ProgressReporter) -> GroupEstimation:
        adapter = self.adapters[group_name]
        target = adapter.preparation_target()
        prepared, profiles, warnings = [], {}, []
        for camera_id in camera_ids:
            settings = self.settings[camera_id]
            profile = load_lens_profile(settings) if not settings.is_panorama else None
            if profile is not None:
                profiles[camera_id] = profile
            preparer = CameraImagePreparer(settings, load_static_mask(settings), profile)
            image = preparer.prepare(read_colour_image(self.session.frame_path(camera_id)), target)
            warnings += [f"{camera_id}: {note}" for note in image.record.notes]
            prepared.append(image)

        work = self.session.estimation_folder() / WORK_FOLDER_NAME / group_name
        if work.exists():
            shutil.rmtree(work)                  # our own scratch folder: the models read every PNG in it
        result = run_model(adapter, self.runner, prepared, camera_ids, work / "input", work / "output", progress.log)
        warnings += result.warnings

        depth = np.asarray(result.depth, np.float32)
        valid = np.stack([image.valid_mask for image in prepared]) & np.isfinite(depth) & (depth > 0)
        estimation = GroupEstimation(
            group_name=group_name, camera_ids=list(camera_ids),
            projections=[self.settings[c].projection if not self.settings[c].is_panorama else "equirect" for c in camera_ids],
            camera_to_world=np.asarray(result.camera_to_world, np.float64), depth=depth, valid=valid,
            images=np.stack([image.image_bgr[..., ::-1] for image in prepared]), confidence=result.confidence,
            records=[image.record for image in prepared],
            lat_ranges=[(self.settings[c].lat_top_deg, self.settings[c].lat_bottom_deg) if self.settings[c].is_panorama
                        else None for c in camera_ids])
        if result.intrinsics_model is not None:
            for index, camera_id in enumerate(camera_ids):
                K = result.intrinsics_model[index]       # principal point w/2, h/2 = already pixel-centre (VGGTAdapter)
                estimation.intrinsics_model[camera_id] = {"fx": float(K[0, 0]), "fy": float(K[1, 1]),
                                                          "cx": float(K[0, 2]), "cy": float(K[1, 2])}
                from_vggt = model_intrinsics_to_full_resolution(K, prepared[index].record, "vggt")
                full = dict(from_vggt)
                profile = profiles.get(camera_id)
                if profile is not None:
                    scaled = profile.scaled_to(prepared[index].record.source_size)
                    if scaled is not None:
                        full = {"fx": scaled.fx, "fy": scaled.fy, "cx": scaled.cx, "cy": scaled.cy,
                                "source": scaled.source}
                        if abs(scaled.fx - from_vggt["fx"]) / scaled.fx > SAME_MODEL_FOCAL_TOLERANCE:
                            warnings.append(f"{camera_id}: VGGT's focal ({from_vggt['fx']:.0f} px) differs from the lens "
                                            f"profile's ({scaled.fx:.0f} px) by more than "
                                            f"{SAME_MODEL_FOCAL_TOLERANCE:.0%}: was the zoom changed after the profile was made?")
                if profile is None:
                    warnings.append(f"{camera_id}: no lens profile, VGGT's focal ({from_vggt['fx']:.0f} px) is used; "
                                    f"{LENS_PROFILE_HOW_TO}")
                full["vggt_fx"], full["vggt_fy"] = from_vggt["fx"], from_vggt["fy"]
                estimation.intrinsics_full[camera_id] = full
        estimation.warnings = warnings + check_group_estimation(estimation, self.settings)
        estimation.save(self.session.estimation_folder())
        return estimation

    def run_all(self, progress: ProgressReporter) -> list[str]:
        """Every group, then estimate.json. A failing group raises (the step is then not done)."""
        warnings = self.check_session()
        for line in warnings:
            progress.log(f"WARNING {line}")
        groups = self.camera_groups()
        if PANORAMA_GROUP not in groups:
            warnings.append("no panorama camera was captured: there is no reference group")
        estimations = {}
        for number, (group_name, camera_ids) in enumerate(groups.items()):
            progress(int(100 * number / len(groups)), f"{group_name}: {len(camera_ids)} camera(s)…")
            estimation = self.estimate_group(group_name, camera_ids, progress)
            estimations[group_name] = estimation
            warnings += estimation.warnings
        report = {
            "session_id": self.session.session_id,
            "created": datetime.now().isoformat(timespec="seconds"),
            "groups": {name: {"camera_ids": e.camera_ids, "depth_kind": e.depth_kind,
                              "model_size": list(e.depth.shape[2:0:-1]),
                              "camera_centres": np.round(e.camera_to_world[:, :3, 3], 4).tolist(),
                              "median_depth": [float(np.median(e.depth[i][e.valid[i]])) if e.valid[i].any() else None
                                               for i in range(len(e.camera_ids))]}
                       for name, e in estimations.items()},
            "warnings": warnings,
        }
        self.session.estimation_report_path().write_text(json.dumps(report, indent=2), encoding="utf-8")
        progress(100, f"Estimated {sum(len(e.camera_ids) for e in estimations.values())} camera(s)"
                      + (f", {len(warnings)} warning(s)" if warnings else ""))
        return warnings
