"""
alignment_step.py – block 3: from the two estimated groups to rig.json (section F §4).

    point_from_click         a click in a camera image → a 3D point of its group (or why it is refused)
    align_ottica_group       Sim3 Ottica group → reference from the same points picked in both
    refine_with_icp          optional; kept only if the pick residuals don't get worse
    reference_cloud_overlay  the reference cloud drawn into an Ottica image (visual check)
    apply_metric_scale       metres per reference unit from the tape measurements
    find_floor_candidates / level_from_floor_clicks / level_floor / choose_origin_camera
    write_rig                rig.json + report.json + merged.ply + valid_masks/<camera_id>.png

Pure state + maths: no Qt (the window in 2.4 calls these). Warnings never block (rule 4);
only missing prerequisites (no picks yet, no scale, no floor) raise.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from intrinsics.intrinsics_profile import load_lens_profile
from pose_calibration import alignment_maths as maths
from pose_calibration.estimation_step import OTTICA_GROUP, PANORAMA_GROUP, GroupEstimation
from pose_calibration.session_folder import PoseCalibrationSessionFolder
from shared.camera_rig import CameraRig, CameraRigEntry, DepthReference
from shared.camera_settings import CameraSettings
from shared.image_preparation import FULL_RESOLUTION, CameraImagePreparer, load_static_mask, read_colour_image

MEASUREMENT_WARNING = 0.03          # a measurement off by more than 3 % is flagged
FLOOR_RANSAC_THRESHOLD_M = 0.03
ICP_DISTANCE_FRACTION = 0.05        # ICP pairs farther than 5 % of the reference median depth are ignored
MERGED_CLOUD_STRIDE = 2             # every 2nd model pixel in merged.ply
CLOUD_SAMPLE = 150_000              # points per cloud for ICP / floor search


@dataclass
class CorrespondencePick:
    point_label: str                        # "P1", "P2"… the same label in both pickings
    camera_id: str
    pixel_full_res: tuple[float, float]     # pixel centres at source resolution
    point_group_units: np.ndarray           # (3,) in the camera's group


@dataclass
class TapeMeasurement:
    kind: str                               # "points" (two picked reference points) | "cameras" (two camera centres)
    first: str
    second: str
    metres: float                           # cameras: measured to the FRONT OF THE LENS (user 2026-12-10)
    role: str                               # "fit" | "check"

    @property
    def name(self) -> str:
        return f"{self.first}–{self.second}"


@dataclass
class AlignmentResult:
    scale: float
    rotation: np.ndarray
    translation: np.ndarray
    residuals_by_label: dict[str, float]    # % of the reference median camera-to-point distance
    residuals_by_camera: dict[str, float]   # mean over the picks made in that Ottica camera
    flagged_labels: list[str]
    refined_with_icp: bool
    warnings: list[str] = field(default_factory=list)
    icp_summary: dict | None = None


@dataclass
class ScaleResult:
    metres_per_unit: float
    median_ratio: float
    deviation_by_measurement: dict[str, float]   # % (fit and check)
    check_passed: bool | None
    warnings: list[str] = field(default_factory=list)


class RigAlignmentStep:
    def __init__(self, session: PoseCalibrationSessionFolder, settings: dict[str, CameraSettings]):
        self.session = session
        self.settings = settings
        folder = session.estimation_folder()
        self.reference = GroupEstimation.load(folder, PANORAMA_GROUP)
        self.ottica = GroupEstimation.load(folder, OTTICA_GROUP) if (folder / f"{OTTICA_GROUP}.npz").is_file() else None
        self.alignment: AlignmentResult | None = None
        self.reference_picks: list[CorrespondencePick] = []
        self.ottica_picks: list[CorrespondencePick] = []
        self.scale: ScaleResult | None = None
        self.measurements: list[TapeMeasurement] = []
        self.floor: maths.PlaneCandidate | None = None
        self.origin_camera_id = self.default_origin_camera()

    # ── groups ──
    def group_of(self, camera_id: str) -> GroupEstimation:
        for group in (self.reference, self.ottica):
            if group is not None and camera_id in group.camera_ids:
                return group
        raise KeyError(f"{camera_id} was not estimated")

    def _sim3(self) -> tuple[float, np.ndarray, np.ndarray]:
        if self.alignment is None:
            return 1.0, np.eye(3), np.zeros(3)
        return self.alignment.scale, self.alignment.rotation, self.alignment.translation

    def to_reference(self, group: GroupEstimation, points: np.ndarray) -> np.ndarray:
        """Group-unit points → reference units (the Ottica group needs the alignment first)."""
        if group is self.reference:
            return np.asarray(points, np.float64)
        if self.alignment is None:
            raise ValueError("align the Ottica group first")
        return maths.apply_similarity(points, *self._sim3())

    def camera_centre_reference(self, camera_id: str) -> np.ndarray:
        group = self.group_of(camera_id)
        return self.to_reference(group, group.camera_to_world[group.index_of(camera_id)][:3, 3])

    # ── picking ──
    def point_from_click(self, point_label: str, camera_id: str, pixel_full_res: tuple[float, float]
                         ) -> CorrespondencePick | str:
        group = self.group_of(camera_id)
        index = group.index_of(camera_id)
        uv_model = group.records[index].source_to_output_pixel([pixel_full_res])[0]
        point, reason = maths.point_at_model_pixel(
            group.depth[index], group.valid[index], uv_model, group.projections[index],
            group.intrinsics_model.get(camera_id), group.lat_ranges[index], group.camera_to_world[index])
        if point is None:
            return reason
        return CorrespondencePick(point_label, camera_id, (float(pixel_full_res[0]), float(pixel_full_res[1])), point)

    def check_picks(self, picks: list[CorrespondencePick]) -> tuple[bool, list[str]]:
        return maths.point_configuration_problems(np.array([pick.point_group_units for pick in picks]))

    def save_picks(self, reference_picks: list[CorrespondencePick], ottica_picks: list[CorrespondencePick]) -> None:
        def as_dicts(picks):
            return [{"point_label": p.point_label, "camera_id": p.camera_id, "pixel_full_res": list(p.pixel_full_res),
                     "point_group_units": np.asarray(p.point_group_units).tolist()} for p in picks]
        self.session.alignment_folder().mkdir(parents=True, exist_ok=True)
        self.session.picks_path().write_text(json.dumps(
            {"reference": as_dicts(reference_picks), "ottica": as_dicts(ottica_picks)}, indent=2), encoding="utf-8")

    def load_picks(self) -> tuple[list[CorrespondencePick], list[CorrespondencePick]]:
        if not self.session.picks_path().is_file():
            return [], []
        data = json.loads(self.session.picks_path().read_text(encoding="utf-8"))
        def picks(items):
            return [CorrespondencePick(d["point_label"], d["camera_id"], tuple(d["pixel_full_res"]),
                                       np.array(d["point_group_units"], np.float64)) for d in items]
        return picks(data.get("reference", [])), picks(data.get("ottica", []))

    # ── Sim3 ──
    def _residuals(self, scale, rotation, translation) -> tuple[dict[str, float], dict[str, float]]:
        reference_by_label = {p.point_label: p for p in self.reference_picks}
        distances = [np.linalg.norm(p.point_group_units - self.camera_centre_reference(p.camera_id))
                     for p in self.reference_picks]
        unit = float(np.median(distances)) or 1.0
        by_label, by_camera = {}, {}
        for pick in self.ottica_picks:
            moved = maths.apply_similarity(pick.point_group_units[None], scale, rotation, translation)[0]
            residual = 100.0 * np.linalg.norm(moved - reference_by_label[pick.point_label].point_group_units) / unit
            by_label[pick.point_label] = float(residual)
            by_camera.setdefault(pick.camera_id, []).append(residual)
        return by_label, {camera_id: float(np.mean(values)) for camera_id, values in by_camera.items()}

    def align_ottica_group(self, reference_picks: list[CorrespondencePick], ottica_picks: list[CorrespondencePick]
                           ) -> AlignmentResult:
        reference_labels = [p.point_label for p in reference_picks]
        ottica_by_label = {p.point_label: p for p in ottica_picks}
        if sorted(reference_labels) != sorted(ottica_by_label) or len(set(reference_labels)) != len(reference_labels):
            raise ValueError("pick the same points (same labels, once each) in both pickings: "
                             f"reference {reference_labels}, Ottica {[p.point_label for p in ottica_picks]}")
        ordered_ottica = [ottica_by_label[label] for label in reference_labels]
        usable, warnings = self.check_picks(reference_picks)
        usable_ottica, ottica_warnings = self.check_picks(ordered_ottica)
        if not (usable and usable_ottica):
            raise ValueError("; ".join(warnings + ottica_warnings))
        warnings += [f"Ottica picks: {w}" for w in ottica_warnings]
        scale, rotation, translation = maths.umeyama_alignment(
            np.array([p.point_group_units for p in ordered_ottica]), np.array([p.point_group_units for p in reference_picks]))
        self.reference_picks, self.ottica_picks = list(reference_picks), ordered_ottica
        by_label, by_camera = self._residuals(scale, rotation, translation)
        flagged = maths.flag_outliers(by_label)
        if flagged:
            warnings.append(f"point(s) {', '.join(flagged)} fit much worse than the others (> {maths.OUTLIER_FACTOR:.0f}× the "
                            f"median): wrong point clicked in one of the two pickings?")
        self.alignment = AlignmentResult(scale, rotation, translation, by_label, by_camera, flagged, False, warnings)
        return self.alignment

    def _cloud(self, group: GroupEstimation, sample: int = CLOUD_SAMPLE, seed: int = 0, stride: int = 1
               ) -> tuple[np.ndarray, np.ndarray]:
        """Valid points of a group in its own units + their RGB colours (random sample or stride)."""
        points, colours = [], []
        for index in range(len(group.camera_ids)):
            valid = group.valid[index][::stride, ::stride]
            points.append(group.group_points(index)[::stride, ::stride][valid])
            colours.append(group.images[index][::stride, ::stride][valid])
        points, colours = np.concatenate(points), np.concatenate(colours)
        if sample and len(points) > sample:
            chosen = np.random.default_rng(seed).choice(len(points), sample, replace=False)
            points, colours = points[chosen], colours[chosen]
        return points, colours

    def refine_with_icp(self) -> AlignmentResult:
        """ICP on the clouds (rigid, scale fixed); kept only if the pick residuals don't worsen."""
        if self.alignment is None or self.ottica is None:
            raise ValueError("align the Ottica group first")
        old = self.alignment
        reference_points, _ = self._cloud(self.reference)
        ottica_points = maths.apply_similarity(self._cloud(self.ottica, sample=50_000)[0], *self._sim3())
        max_distance = ICP_DISTANCE_FRACTION * float(np.median(np.linalg.norm(
            reference_points - self.reference.camera_to_world[:, :3, 3].mean(axis=0), axis=1)))
        rotation_icp, translation_icp, summary = maths.icp_rigid(ottica_points, reference_points, max_distance)
        scale = old.scale
        rotation = rotation_icp @ old.rotation
        translation = rotation_icp @ old.translation + translation_icp
        by_label, by_camera = self._residuals(scale, rotation, translation)
        before, after = float(np.mean(list(old.residuals_by_label.values()))), float(np.mean(list(by_label.values())))
        summary.update(pick_residual_before_pct=before, pick_residual_after_pct=after, max_distance=max_distance)
        if after <= before * 1.001:
            self.alignment = AlignmentResult(scale, rotation, translation, by_label, by_camera,
                                             maths.flag_outliers(by_label), True,
                                             [w for w in old.warnings if "fit much worse" not in w], summary)
        else:
            self.alignment = AlignmentResult(old.scale, old.rotation, old.translation, old.residuals_by_label,
                                             old.residuals_by_camera, old.flagged_labels, False,
                                             old.warnings + [f"ICP not kept: the pick residuals would grow from "
                                                             f"{before:.2f} % to {after:.2f} %"], summary)
        return self.alignment

    def reference_cloud_overlay(self, ottica_camera_id: str, magnify: int = 2) -> np.ndarray:
        """BGR image: the Ottica's model input (dimmed) with the reference cloud drawn over it in
        its own colours (nearest point wins). Good alignment = the drawn room lines up with the image."""
        if self.alignment is None:
            raise ValueError("align the Ottica group first")
        index = self.ottica.index_of(ottica_camera_id)
        points, colours = self._cloud(self.reference, sample=400_000)
        scale, rotation, translation = self._sim3()
        in_group = (points - translation) @ rotation / scale                      # inverse Sim3
        camera_to_world = self.ottica.camera_to_world[index]
        in_camera = (in_group - camera_to_world[:3, 3]) @ camera_to_world[:3, :3]
        intrinsics = self.ottica.intrinsics_model[ottica_camera_id]
        height, width = self.ottica.depth.shape[1:]
        in_front = in_camera[:, 2] > 1e-6
        in_camera, colours = in_camera[in_front], colours[in_front]
        u = intrinsics["fx"] * in_camera[:, 0] / in_camera[:, 2] + intrinsics["cx"]
        v = intrinsics["fy"] * in_camera[:, 1] / in_camera[:, 2] + intrinsics["cy"]
        size = (width * magnify, height * magnify)
        columns, rows = np.floor(u * magnify).astype(int), np.floor(v * magnify).astype(int)
        inside = (columns >= 0) & (columns < size[0]) & (rows >= 0) & (rows < size[1])
        order = np.argsort(-in_camera[inside, 2])                                 # far first, near overwrites
        image = cv2.resize(self.ottica.images[index][..., ::-1], size, interpolation=cv2.INTER_NEAREST) // 2
        image[rows[inside][order], columns[inside][order]] = colours[inside][order][:, ::-1]
        return image

    # ── scale ──
    def model_distance(self, measurement: TapeMeasurement) -> float:
        if measurement.kind == "points":
            by_label = {p.point_label: p.point_group_units for p in self.reference_picks}
            missing = [label for label in (measurement.first, measurement.second) if label not in by_label]
            if missing:
                raise ValueError(f"{measurement.name}: point(s) {missing} were not picked in the reference")
            return float(np.linalg.norm(by_label[measurement.first] - by_label[measurement.second]))
        if measurement.kind == "cameras":
            return float(np.linalg.norm(self.camera_centre_reference(measurement.first)
                                        - self.camera_centre_reference(measurement.second)))
        raise ValueError(f"unknown measurement kind {measurement.kind!r}")

    def apply_metric_scale(self, measurements: list[TapeMeasurement]) -> ScaleResult:
        fit = [m for m in measurements if m.role == "fit"]
        if not fit:
            raise ValueError("at least one measurement must have the role 'fit'")
        distances = {m.name: self.model_distance(m) for m in measurements}
        metres_per_unit, median_ratio = maths.metric_scale([m.metres for m in fit], [distances[m.name] for m in fit])
        deviations = {m.name: 100.0 * maths.measurement_deviation(metres_per_unit, distances[m.name], m.metres)
                      for m in measurements}
        warnings = [f"{name}: off by {value:+.1f} %" for name, value in deviations.items()
                    if abs(value) > 100 * MEASUREMENT_WARNING]
        checks = [m for m in measurements if m.role == "check"]
        if not checks:
            warnings.append("no 'check' measurement: the scale can't be verified")
        elif self.ottica is not None and not any(
                m.kind == "cameras" and {m.first, m.second} & set(self.ottica.camera_ids) for m in checks):
            warnings.append("no check measurement involving an Ottica camera: VGGT's camera and depth scales "
                            "may disagree; measure an Ottica lens front to another camera")
        if abs(median_ratio / metres_per_unit - 1) > 0.02:
            warnings.append(f"the fit measurements disagree (median ratio {median_ratio:.4f} vs mean "
                            f"{metres_per_unit:.4f} m/unit)")
        check_passed = all(abs(deviations[m.name]) <= 100 * MEASUREMENT_WARNING for m in checks) if checks else None
        self.measurements = list(measurements)
        self.scale = ScaleResult(metres_per_unit, median_ratio, deviations, check_passed, warnings)
        return self.scale

    def save_measurements(self, measurements: list[TapeMeasurement]) -> None:
        self.session.alignment_folder().mkdir(parents=True, exist_ok=True)
        self.session.measurements_path().write_text(json.dumps([asdict(m) for m in measurements], indent=2),
                                                    encoding="utf-8")

    def load_measurements(self) -> list[TapeMeasurement]:
        if not self.session.measurements_path().is_file():
            return []
        return [TapeMeasurement(**d) for d in json.loads(self.session.measurements_path().read_text(encoding="utf-8"))]

    # ── floor and origin ──
    def up_hint(self) -> np.ndarray:
        """Mean of the reference cameras' "up" (−y camera axis) in reference coordinates."""
        up = -self.reference.camera_to_world[:, :3, 1].mean(axis=0)
        return up / np.linalg.norm(up)

    def _require_scale(self) -> float:
        if self.scale is None:
            raise ValueError("apply the tape measurements first (the floor search works in metres)")
        return self.scale.metres_per_unit

    def find_floor_candidates(self) -> list[maths.PlaneCandidate]:
        k = self._require_scale()
        points = self._cloud(self.reference, sample=300_000)[0] * k
        centres = self.reference.camera_to_world[:, :3, 3] * k
        return maths.floor_candidates(points, centres, self.up_hint(), FLOOR_RANSAC_THRESHOLD_M)

    def level_from_floor_clicks(self, clicks: list[tuple[str, tuple[float, float]]]) -> maths.PlaneCandidate | str:
        k = self._require_scale()
        points = []
        for camera_id, pixel in clicks:
            pick = self.point_from_click("floor", camera_id, pixel)
            if isinstance(pick, str):
                return f"{camera_id} {pixel}: {pick}"
            points.append(self.to_reference(self.group_of(camera_id), pick.point_group_units[None])[0] * k)
        if len(points) < 3:
            return "click at least 3 floor points"
        usable, problems = maths.point_configuration_problems(np.array(points))
        if not usable:
            return "; ".join(problems)
        normal, offset = maths.orient_plane(*maths.fit_plane(np.array(points)), self.up_hint())
        centres = self.reference.camera_to_world[:, :3, 3] * k
        return maths.PlaneCandidate(normal, offset, len(points), bool(np.all(centres @ normal + offset > 0)), "clicks")

    def level_floor(self, plane: maths.PlaneCandidate) -> list[str]:
        self.floor = plane
        warnings = []
        if plane.normal @ self.up_hint() < maths.FLOOR_ALIGNMENT:
            warnings.append("the chosen floor is tilted more than ~25° from the cameras' up: is it really the floor?")
        if not plane.below_cameras:
            warnings.append("some reference camera is below the chosen floor")
        return warnings

    def default_origin_camera(self) -> str:
        """The first plain (non-stereo) panorama camera: an Insta, never the Suometry (section F §4 step 8)."""
        for camera_id in self.reference.camera_ids:
            if self.settings.get(camera_id) and self.settings[camera_id].projection == "equirect":
                return camera_id
        return self.reference.camera_ids[0]

    def choose_origin_camera(self, camera_id: str) -> None:
        if camera_id not in self.reference.camera_ids:
            raise ValueError("the origin must be a panorama (reference) camera")
        if self.settings.get(camera_id) and self.settings[camera_id].projection != "equirect":
            raise ValueError("a stereo panorama (the Suometry) can't be the origin: its eye is not single-viewpoint")
        self.origin_camera_id = camera_id

    # ── rig.json ──
    def write_rig(self) -> CameraRig:
        if self.ottica is not None and self.alignment is None:
            raise ValueError("align the Ottica group first")
        k = self._require_scale()
        if self.floor is None:
            raise ValueError("choose the floor first")
        origin_index = self.reference.index_of(self.origin_camera_id)
        origin_pose = self.reference.camera_to_world[origin_index]
        levelling = maths.levelling_rotation(self.floor.normal, origin_pose[:3, 2])
        origin_metric = k * origin_pose[:3, 3]
        floor_z = float(-self.floor.offset - self.floor.normal @ origin_metric)

        folder = self.session.alignment_folder()
        masks_folder = folder / "valid_masks"
        masks_folder.mkdir(parents=True, exist_ok=True)
        entries, cloud_points, cloud_colours = [], [], []
        for group in (self.reference, self.ottica):
            if group is None:
                continue
            sim3 = self._sim3() if group is self.ottica else (1.0, np.eye(3), np.zeros(3))
            to_metres = k * sim3[0]
            for index, camera_id in enumerate(group.camera_ids):
                settings = self.settings[camera_id]
                pose = maths.compose_world_pose(group.camera_to_world[index], *sim3, k, levelling, origin_metric)
                frame = read_colour_image(self.session.frame_path(camera_id))
                profile = load_lens_profile(settings) if not settings.is_panorama else None
                full = CameraImagePreparer(settings, load_static_mask(settings), profile).prepare(frame, FULL_RESOLUTION)
                mask_path = masks_folder / f"{camera_id}.png"
                cv2.imencode(".png", full.valid_mask.astype(np.uint8) * 255)[1].tofile(str(mask_path))
                metric_depth = group.depth[index][group.valid[index]] * to_metres
                record = group.records[index]
                intrinsics = None
                if group.projections[index] == "perspective":
                    intrinsics = {key: group.intrinsics_full[camera_id][key] for key in ("fx", "fy", "cx", "cy", "source")}
                entries.append(CameraRigEntry(
                    camera_id=camera_id, name=settings.name, projection=group.projections[index],
                    preparation_fingerprint=settings.preparation_fingerprint(),
                    texture_resolution=full.record.output_size, source_resolution=record.source_size,
                    intrinsics=intrinsics,
                    lat_range_deg=group.lat_ranges[index] if group.projections[index] != "perspective" else None,
                    camera_to_world=pose,
                    depth_reference=DepthReference(
                        self.session.estimation_folder(), group.group_name, index, group.depth_kind, record, to_metres,
                        float(np.percentile(metric_depth, 1)) if metric_depth.size else 0.0,
                        float(np.percentile(metric_depth, 99)) if metric_depth.size else 0.0),
                    valid_mask_path=mask_path, calibration_still_path=self.session.frame_path(camera_id),
                    source_projection=settings.projection,
                    preparation={"flip": settings.flip, "stereo_eye": settings.stereo_eye,
                                 "eye_rows": list(record.eye_rows) if record.eye_rows else None,
                                 "lens_profile": str(settings.lens_profile_path) if settings.lens_profile_path else None,
                                 "undistorted": record.undistorted}))
                # merged cloud, world metres
                valid = group.valid[index][::MERGED_CLOUD_STRIDE, ::MERGED_CLOUD_STRIDE]
                points = group.camera_points(index)[::MERGED_CLOUD_STRIDE, ::MERGED_CLOUD_STRIDE][valid]
                world = (points * to_metres) @ pose[:3, :3].T + pose[:3, 3]
                cloud_points.append(world)
                cloud_colours.append(group.images[index][::MERGED_CLOUD_STRIDE, ::MERGED_CLOUD_STRIDE][valid])
        maths.write_ply(folder / "merged.ply", np.concatenate(cloud_points), np.concatenate(cloud_colours))

        alignment = {
            "metres_per_reference_unit": k,
            "sim3_ottica_to_reference": {"scale": self._sim3()[0], "rotation": self._sim3()[1], "translation": self._sim3()[2]},
            "refined_with_icp": bool(self.alignment and self.alignment.refined_with_icp),
            "levelling_rotation": levelling, "origin_metric": origin_metric,
            "floor": {"normal": self.floor.normal, "offset": self.floor.offset, "source": self.floor.source},
            "pick_residuals_cm": self._pick_residuals_cm(),
            "measurement_deviations_pct": self.scale.deviation_by_measurement,
            "check_passed": self.scale.check_passed,
        }
        rig = CameraRig(session_id=self.session.session_id, floor_z=floor_z, reference_camera_id=self.origin_camera_id,
                        cameras=entries, alignment=alignment)
        report = {
            "created": datetime.now().isoformat(timespec="seconds"),
            "picks": {"reference": len(self.reference_picks), "ottica": len(self.ottica_picks)},
            "alignment": None if self.alignment is None else {
                "residuals_pct": self.alignment.residuals_by_label, "residuals_by_camera_pct": self.alignment.residuals_by_camera,
                "flagged": self.alignment.flagged_labels, "icp": self.alignment.icp_summary,
                "warnings": self.alignment.warnings},
            "scale": asdict(self.scale),
            "measurements": [asdict(m) for m in self.measurements],
            "floor_z": floor_z,
            "camera_centres_world": {e.camera_id: np.round(e.camera_to_world[:3, 3], 4).tolist() for e in entries},
        }
        (folder / "report.json").write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")
        rig.save(self.session.rig_path())                       # last: rig.json = the step is done
        return rig

    def _pick_residuals_cm(self) -> dict[str, float]:
        if self.alignment is None or not self.reference_picks:
            return {}
        reference_by_label = {p.point_label: p.point_group_units for p in self.reference_picks}
        k = self.scale.metres_per_unit
        return {p.point_label: float(100 * k * np.linalg.norm(
            maths.apply_similarity(p.point_group_units[None], *self._sim3())[0] - reference_by_label[p.point_label]))
            for p in self.ottica_picks}


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return str(value)
