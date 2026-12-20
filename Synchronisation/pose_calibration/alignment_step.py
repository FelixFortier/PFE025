"""
alignment_step.py – block 3: from the two estimated groups to rig.json (section F §4).

    point_from_click         a click in a camera image → a 3D point of its group (or why it is refused)
    align_ottica_group       Sim3 Ottica group → reference from the same points picked in both
    refine_with_icp          optional; kept only if the pick residuals don't get worse
    reference_cloud_overlay  the reference cloud drawn into an Ottica image (visual check)
    apply_metric_scale       metres per reference unit from the tape measurements
    find_floor_candidates / level_from_floor_clicks / level_floor / choose_origin_camera
    write_rig                rig.json + report.json + merged.ply + valid_masks/<camera_id>.png

2.6 (decision 2026-12-11), the way the window now aligns: every point clicked in every camera
that sees it (PointClick), then
    start_solution / guides  Insta poses from PanoVGGT, points where their rays meet, Otticas by PnP
    solve                    bundle adjustment of every camera and point (bundle_adjustment.py),
                             metres from the 'fit' tapes; mismatch, uncertainty, tape checks
    level_from_floor_points  the floor through 3+ solved points ticked "on the floor"
    write_rig                uses the adjusted poses when `bundle` is set (the Sim3 path otherwise)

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
from pose_calibration import bundle_adjustment as ba
from pose_calibration.estimation_step import OTTICA_GROUP, PANORAMA_GROUP, GroupEstimation
from pose_calibration.session_folder import PoseCalibrationSessionFolder
from shared.camera_rig import CameraRig, CameraRigEntry, DepthReference
from shared.camera_settings import CameraSettings
from shared.geometry import unproject_erp, unproject_perspective
from shared.image_preparation import FULL_RESOLUTION, CameraImagePreparer, load_static_mask, read_colour_image

MEASUREMENT_WARNING = 0.03          # a measurement off by more than 3 % is flagged
FOCAL_SUGGESTION = 0.03             # clicks wanting an Ottica focal length off by more than this → ask
FLOOR_RANSAC_THRESHOLD_M = 0.03
ICP_DISTANCE_FRACTION = 0.05        # ICP pairs farther than 5 % of the reference median depth are ignored
MERGED_CLOUD_STRIDE = 2             # every 2nd model pixel in merged.ply
CLOUD_SAMPLE = 150_000              # points per cloud for ICP / floor search
POSITION_UNCERTAINTY_WARNING_CM = 5.0
ROTATION_UNCERTAINTY_WARNING_DEG = 0.5
MIN_RAY_ANGLE_DEG = 2.0             # a point whose rays are nearly parallel has an unknown depth


@dataclass
class CorrespondencePick:
    point_label: str                        # "P1", "P2"… the same label in both pickings
    camera_id: str
    pixel_full_res: tuple[float, float]     # pixel centres at source resolution
    point_group_units: np.ndarray           # (3,) in the camera's group


@dataclass
class PointClick:
    """2.6: one physical point (label) clicked in one camera. The same label in several cameras."""
    point_label: str
    camera_id: str
    pixel_full_res: tuple[float, float]     # pixel centres at source resolution (Otticas: undistorted frame)


@dataclass
class StartSolution:
    """Rough poses and points (reference units) the adjustment starts from."""
    camera_to_world: dict[str, np.ndarray]
    points: dict[str, np.ndarray]
    warnings: list[str] = field(default_factory=list)


@dataclass
class BundleSummary:
    camera_to_world: dict[str, np.ndarray]          # metres, reference axes, origin camera unchanged
    points: dict[str, np.ndarray]                   # metres
    mismatch_by_click: dict[tuple[str, str], float] # (label, camera) → px
    mismatch_by_camera: dict[str, float]            # rms px
    position_uncertainty_cm: dict[str, float]
    rotation_uncertainty_deg: dict[str, float]
    depth_to_metres: dict[str, float]               # per camera: model depth × this = metres
    deviation_by_measurement: dict[str, float]      # % (fit and check)
    check_passed: bool | None
    noise_px: float
    warnings: list[str] = field(default_factory=list)
    tape_from_clicks: dict[str, float] = field(default_factory=dict)   # fit tape → metres from the clicks + median tape scale
    focal_suggestions: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    # Ottica → (fx used now, fx the clicks want, ± of that): only when off by more than FOCAL_SUGGESTION
    held_out_cm: dict[str, float] = field(default_factory=dict)
    # fit tape → rig minus tape (cm) when the solve is redone WITHOUT that tape: the honest error. A fit
    # tape's own deviation is small by construction (the solve was pulled to it); this one is not.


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


def duplicate_tapes(measurements: list[TapeMeasurement]) -> list[str]:
    """Tapes that measure a pair already measured (in either order) or a point to itself."""
    problems, seen = [], {}
    for row, m in enumerate(measurements, start=1):
        if not m.first or not m.second:
            continue
        if m.first == m.second:
            problems.append(f"row {row}: {m.name} measures {m.first} to itself")
            continue
        key = (m.kind, frozenset((m.first, m.second)))
        if key in seen:
            problems.append(f"row {row}: {m.name} is already measured in row {seen[key]}")
        else:
            seen[key] = row
    return problems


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
        self.bundle: BundleSummary | None = None          # 2.6: when set, write_rig uses it (not the Sim3)
        self.focal_scale: dict[str, float] = {}           # Ottica → × its lens-profile focal length (user accepted)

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

    # ── 2.6: bundle adjustment ──
    def all_camera_ids(self) -> list[str]:
        return list(self.reference.camera_ids) + (list(self.ottica.camera_ids) if self.ottica is not None else [])

    def intrinsics_of(self, camera_id: str) -> dict:
        """A perspective camera's intrinsics (full resolution), with the focal length from the
        clicks when the user accepted one."""
        k = dict(self.group_of(camera_id).intrinsics_full[camera_id])
        scale = self.focal_scale.get(camera_id, 1.0)
        if scale != 1.0:
            k["fx"], k["fy"] = k["fx"] * scale, k["fy"] * scale
            k["source"] = f"{k.get('source', '?')}, focal × {scale:.4f} from the alignment clicks"
        return k

    def ray_of(self, camera_id: str, pixel_full_res: tuple[float, float]) -> np.ndarray:
        """A click (source pixel centres; Otticas: the undistorted frame) → unit ray in camera axes."""
        group = self.group_of(camera_id)
        index = group.index_of(camera_id)
        if group.projections[index] == "perspective":
            ray = unproject_perspective([pixel_full_res], self.intrinsics_of(camera_id))[0]
        else:
            uv_model = group.records[index].source_to_output_pixel([pixel_full_res])[0]
            height, width = group.depth.shape[1:]
            ray = unproject_erp([uv_model], width, height, group.lat_ranges[index] or (90.0, -90.0))[0]
        return ray / np.linalg.norm(ray)

    def radians_per_pixel(self, camera_id: str) -> float:
        group = self.group_of(camera_id)
        index = group.index_of(camera_id)
        if group.projections[index] == "perspective":
            return 1.0 / self.intrinsics_of(camera_id)["fx"]
        crop = group.records[index].crop_box
        return 2 * np.pi / (crop[2] - crop[0])

    def project(self, camera_id: str, camera_to_world: np.ndarray, point: np.ndarray) -> tuple[float, float] | None:
        """A 3D point → its source pixel in that camera, or None when it can't be seen there."""
        group = self.group_of(camera_id)
        index = group.index_of(camera_id)
        v = camera_to_world[:3, :3].T @ (np.asarray(point, np.float64) - camera_to_world[:3, 3])
        record = group.records[index]
        if group.projections[index] == "perspective":
            if v[2] <= 1e-6:
                return None
            k = self.intrinsics_of(camera_id)
            u, w = k["fx"] * v[0] / v[2] + k["cx"], k["fy"] * v[1] / v[2] + k["cy"]
            width, height = record.source_size
            return (float(u), float(w)) if 0 <= u <= width and 0 <= w <= height else None
        height, width = group.depth.shape[1:]
        lat_top, lat_bottom = np.radians(group.lat_ranges[index] or (90.0, -90.0))
        longitude = np.arctan2(v[0], v[2])
        latitude = np.arcsin(np.clip(-v[1] / np.linalg.norm(v), -1, 1))
        row = (lat_top - latitude) / (lat_top - lat_bottom) * height
        if not 0 <= row <= height:
            return None
        source = record.output_to_source_pixel([[(longitude / (2 * np.pi) + 0.5) * width, row]])[0]
        return float(source[0]), float(source[1])

    @staticmethod
    def clicks_by_label(clicks: list[PointClick]) -> dict[str, dict[str, tuple[float, float]]]:
        by_label: dict[str, dict[str, tuple[float, float]]] = {}
        for click in clicks:
            by_label.setdefault(click.point_label, {})[click.camera_id] = tuple(click.pixel_full_res)
        return by_label

    def _triangulate(self, seen: dict[str, tuple[float, float]], poses: dict[str, np.ndarray]) -> np.ndarray | None:
        cameras = [c for c in seen if c in poses]
        if len(cameras) < 2:
            return None
        directions = np.array([poses[c][:3, :3] @ self.ray_of(c, seen[c]) for c in cameras])
        if ba.ray_angle_deg(directions) < MIN_RAY_ANGLE_DEG:
            return None
        return ba.triangulate(np.array([poses[c][:3, 3] for c in cameras]), directions)

    def start_solution(self, clicks: list[PointClick]) -> StartSolution:
        """Instas as PanoVGGT placed them; points where their Insta rays meet; each Ottica by PnP on
        those points; then the remaining points from every placed camera. Reference units."""
        by_label = self.clicks_by_label(clicks)
        poses = {c: self.reference.camera_to_world[i].copy() for i, c in enumerate(self.reference.camera_ids)}
        points, warnings = {}, []
        for label, seen in by_label.items():
            point = self._triangulate(seen, poses)
            if point is not None:
                points[label] = point
        for camera_id in (self.ottica.camera_ids if self.ottica is not None else []):
            shared = [label for label in by_label if camera_id in by_label[label] and label in points]
            pose = None
            if len(shared) >= 4:
                pose = ba.pose_from_rays(np.array([points[l] for l in shared]),
                                         np.array([self.ray_of(camera_id, by_label[l][camera_id]) for l in shared]))
            if pose is None:
                warnings.append(f"{camera_id}: {len(shared)} of its points are also clicked in 2+ Instas; it needs "
                                f"4+ (well spread) to be placed")
            else:
                poses[camera_id] = pose
        for label, seen in by_label.items():
            if label not in points:
                point = self._triangulate(seen, poses)
                if point is not None:
                    points[label] = point
        return StartSolution(poses, points, warnings)

    def guides(self, clicks: list[PointClick]) -> dict[tuple[str, str], tuple[float, float]]:
        """Where each point should appear in the cameras it is not clicked in yet: (label, camera) →
        source pixel. From the last adjustment when there is one, else from the start solution."""
        by_label = self.clicks_by_label(clicks)
        if self.bundle is not None:
            poses = self.bundle.camera_to_world
            points = {label: self._triangulate(seen, poses) for label, seen in by_label.items()}
        else:
            start = self.start_solution(clicks)
            poses, points = start.camera_to_world, start.points
        guides = {}
        for label, point in points.items():
            if point is None:
                continue
            for camera_id, pose in poses.items():
                if camera_id not in by_label[label]:
                    pixel = self.project(camera_id, pose, point)
                    if pixel is not None:
                        guides[(label, camera_id)] = pixel
        return guides

    def save_clicks(self, clicks: list[PointClick], floor_labels: list[str]) -> None:
        path = self.session.picks_path()
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        data["clicks"] = [{"point_label": c.point_label, "camera_id": c.camera_id,
                           "pixel_full_res": list(c.pixel_full_res)} for c in clicks]
        data["floor_points"] = list(floor_labels)
        data["focal_scale"] = dict(self.focal_scale)
        self.session.alignment_folder().mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_clicks(self) -> tuple[list[PointClick], list[str]]:
        path = self.session.picks_path()
        if not path.is_file():
            return [], []
        data = json.loads(path.read_text(encoding="utf-8"))
        clicks = [PointClick(d["point_label"], d["camera_id"], tuple(d["pixel_full_res"])) for d in data.get("clicks", [])]
        self.focal_scale = {c: float(v) for c, v in data.get("focal_scale", {}).items()}
        clicked = {c.point_label for c in clicks}
        return clicks, [label for label in data.get("floor_points", []) if label in clicked]   # drop stale ticks

    @staticmethod
    def _tape_distance(measurement: TapeMeasurement, poses: dict[str, np.ndarray], points: dict[str, np.ndarray]
                       ) -> float:
        if measurement.kind == "cameras":
            table = {c: p[:3, 3] for c, p in poses.items()}
        elif measurement.kind == "points":
            table = points
        else:
            raise ValueError(f"unknown measurement kind {measurement.kind!r}")
        missing = [name for name in (measurement.first, measurement.second) if name not in table]
        if missing:
            raise ValueError(f"{measurement.name}: {', '.join(missing)} not placed (a point needs clicks in 2+ cameras)")
        return float(np.linalg.norm(table[measurement.first] - table[measurement.second]))

    def solve(self, clicks: list[PointClick], measurements: list[TapeMeasurement]) -> BundleSummary:
        """Bundle adjustment of every camera and point; the 'fit' tapes give metres."""
        start = self.start_solution(clicks)
        camera_ids = self.all_camera_ids()
        unplaced = [c for c in camera_ids if c not in start.camera_to_world]
        if unplaced:
            raise ValueError("can't place " + ", ".join(unplaced) + ": " + "; ".join(start.warnings))
        fit = [m for m in measurements if m.role == "fit"]
        if not fit:
            raise ValueError("add at least one tape measurement with the role 'fit' (it gives the metres)")
        by_label = self.clicks_by_label(clicks)
        labels = [label for label in by_label if label in start.points]
        warnings = list(start.warnings)
        skipped = [label for label in by_label if label not in start.points]
        if skipped:
            warnings.append(f"not used (clicked in fewer than 2 cameras, or rays nearly parallel): {', '.join(skipped)}")
        k0 = float(np.mean([m.metres / self._tape_distance(m, start.camera_to_world, start.points) for m in fit]))
        camera_index = {c: i for i, c in enumerate(camera_ids)}
        label_index = {label: i for i, label in enumerate(labels)}
        poses = np.array([start.camera_to_world[c] for c in camera_ids])
        poses[:, :3, 3] *= k0
        points = np.array([start.points[label] for label in labels]) * k0
        observations, keys = [], []
        for label in labels:
            for camera_id, pixel in by_label[label].items():
                if camera_id in camera_index:
                    observations.append(ba.Observation(camera_index[camera_id], label_index[label],
                                                       self.ray_of(camera_id, pixel), self.radians_per_pixel(camera_id)))
                    keys.append((label, camera_id))
        distances = []
        for m in fit:
            index = camera_index if m.kind == "cameras" else label_index
            distances.append(ba.DistanceConstraint(m.kind, index[m.first], index[m.second], m.metres))
        result = ba.bundle_adjust(poses, points, observations, distances, camera_index[self.origin_camera_id])
        warnings += result.warnings
        # A 'fit' tape is trusted almost completely (± 1 cm), so a wrong one bends the solve and the
        # blame lands on good clicks. Re-check: the clicks alone fix the shape (one tape only sets the
        # size); each fit tape then proposes its own scale, the median is the honest one, and a tape
        # whose scale is off from it is the suspect.
        tape_from_clicks = {}
        if len(fit) < 2:
            warnings.append("only one 'fit' tape: it can't be re-checked against the clicks (add a 2nd fit tape)")
        else:
            shape = ba.bundle_adjust(result.camera_to_world, result.points, observations, distances[:1],
                                     camera_index[self.origin_camera_id])
            shape_poses = {c: shape.camera_to_world[i] for c, i in camera_index.items()}
            shape_points = {label: shape.points[i] for label, i in label_index.items()}
            lengths = [self._tape_distance(m, shape_poses, shape_points) for m in fit]
            median = float(np.median([m.metres / length for m, length in zip(fit, lengths)]))
            suspects = []
            for measurement, length in zip(fit, lengths):
                tape_from_clicks[measurement.name] = median * length
                off = measurement.metres / (median * length) - 1
                if abs(off) > MEASUREMENT_WARNING:
                    suspects.append(f"tape {measurement.name}: the clicks and the other tapes say {median * length:.2f} m, "
                                    f"the tape says {measurement.metres:.2f} m ({100 * off:+.0f} %)")
            if suspects and len(fit) == 2:
                warnings.append("the two 'fit' tapes disagree with each other (add a 3rd fit tape to tell which is "
                                "wrong): " + "; ".join(suspects))
            else:
                warnings += [f"{line}: re-measure it, or a wrong point/camera name?" for line in suspects]

        # Lens-profile focal lengths can be off (a checkerboard that missed the image edges): solve once
        # more letting each Ottica's focal length move, and suggest it when the clicks clearly want another
        focal_suggestions = {}
        perspective = [camera_index[c] for c in camera_ids if self.group_of(c).projections[
                       self.group_of(c).index_of(c)] == "perspective" and sum(1 for k in keys if k[1] == c) >= 6]
        if perspective:
            free = ba.bundle_adjust(result.camera_to_world, result.points, observations, distances,
                                    camera_index[self.origin_camera_id], tuple(perspective))
            for i in perspective:
                camera_id = camera_ids[i]
                scale, sd = float(free.focal_scale[i]), float(free.focal_scale_sd[i])
                if abs(scale - 1) > FOCAL_SUGGESTION and abs(scale - 1) > 2 * sd:
                    fx = self.intrinsics_of(camera_id)["fx"]
                    focal_suggestions[camera_id] = (fx, fx * scale, fx * sd)
                    warnings.append(f"{camera_id}: the clicks want a focal length of {fx * scale:.0f} ± {fx * sd:.0f} px, "
                                    f"not {fx:.0f} ({100 * (scale - 1):+.0f} %): the lens profile may be off")

        # Leave-one-out: solve again without each fit tape (from the solved state, so it is quick) and
        # measure that tape on the result. Needs another fit tape left to give the metres.
        held_out_cm = {}
        if len(fit) >= 2:
            for k, measurement in enumerate(fit):
                without = ba.bundle_adjust(result.camera_to_world, result.points, observations,
                                           distances[:k] + distances[k + 1:], camera_index[self.origin_camera_id])
                poses_k = {c: without.camera_to_world[i] for c, i in camera_index.items()}
                points_k = {label: without.points[i] for label, i in label_index.items()}
                held_out_cm[measurement.name] = 100.0 * (self._tape_distance(measurement, poses_k, points_k)
                                                         - measurement.metres)

        solved_poses = {c: result.camera_to_world[i] for c, i in camera_index.items()}
        solved_points = {label: result.points[i] for label, i in label_index.items()}
        mismatch_by_click = {key: float(m) for key, m in zip(keys, result.mismatch_px)}
        mismatch_by_camera, position_cm, rotation_deg = {}, {}, {}
        for camera_id, i in camera_index.items():
            own = [m for (label, c), m in mismatch_by_click.items() if c == camera_id]
            mismatch_by_camera[camera_id] = float(np.sqrt(np.mean(np.square(own)))) if own else float("nan")
            position_cm[camera_id] = float(100 * result.position_uncertainty_m[i])
            rotation_deg[camera_id] = float(result.rotation_uncertainty_deg[i])
            if len(own) < 6:
                warnings.append(f"{camera_id}: only {len(own)} clicked points (6+ recommended, spread over the image)")
            if position_cm[camera_id] > POSITION_UNCERTAINTY_WARNING_CM or rotation_deg[camera_id] > ROTATION_UNCERTAINTY_WARNING_DEG:
                warnings.append(f"{camera_id}: badly determined (± {position_cm[camera_id]:.1f} cm, ± "
                                f"{rotation_deg[camera_id]:.2f}°): add points around it, on other walls/heights")
        unchecked = set()
        for (label, camera_id), m, z, r in zip(keys, result.mismatch_px, result.standardised_mismatch, result.redundancy):
            if r < 0.05:
                unchecked.add(label)
            elif z > ba.HUBER_THRESHOLD:
                warnings.append(f"{label} in {camera_id}: {m:.1f} px off, more than its other clicks allow "
                                f"(×{z:.1f}): wrong spot clicked?")
        if unchecked:
            warnings.append(f"can't be checked (seen by too few cameras, a wrong click there goes unnoticed): "
                            f"{', '.join(sorted(unchecked))}: click them in more cameras")

        deviations = {m.name: 100.0 * (self._tape_distance(m, solved_poses, solved_points) - m.metres) / m.metres
                      for m in measurements}
        checks = [m for m in measurements if m.role == "check"]
        check_passed = all(abs(deviations[m.name]) <= 100 * MEASUREMENT_WARNING for m in checks) if checks else None
        if not checks:
            warnings.append("no 'check' measurement: the result can't be verified independently")
        warnings += [f"tape {name}: off by {value:+.1f} %" for name, value in deviations.items()
                     if abs(value) > 100 * MEASUREMENT_WARNING]

        self.bundle = BundleSummary(solved_poses, solved_points, mismatch_by_click, mismatch_by_camera, position_cm,
                                    rotation_deg, {}, deviations, check_passed, result.noise_px, warnings,
                                    tape_from_clicks, focal_suggestions, held_out_cm)
        self.bundle.depth_to_metres = self._depth_scales(by_label)
        self.measurements = list(measurements)
        self.floor = None
        return self.bundle

    def accept_focal_lengths(self, focal_px: dict[str, float]) -> None:
        """Use these focal lengths (px, fx; fy follows) for the Otticas from now on; solve again after."""
        for camera_id, fx in focal_px.items():
            profile_fx = self.group_of(camera_id).intrinsics_full[camera_id]["fx"]
            self.focal_scale[camera_id] = fx / profile_fx
        self.bundle, self.floor = None, None

    def reset_focal_lengths(self) -> None:
        self.focal_scale = {}
        self.bundle, self.floor = None, None

    def _depth_scales(self, by_label: dict[str, dict[str, tuple[float, float]]]) -> dict[str, float]:
        """Per camera: median of (adjusted distance / model depth) over its clicks (the rig keeps
        the model depth for later blocks)."""
        scales = {}
        for camera_id in self.all_camera_ids():
            group = self.group_of(camera_id)
            index = group.index_of(camera_id)
            pose = self.bundle.camera_to_world[camera_id]
            ratios = []
            for label, seen in by_label.items():
                if camera_id not in seen or label not in self.bundle.points:
                    continue
                depth = self._model_depth(camera_id, seen[camera_id])
                if depth is None:
                    continue
                in_camera = pose[:3, :3].T @ (self.bundle.points[label] - pose[:3, 3])
                metric = in_camera[2] if group.projections[index] == "perspective" else np.linalg.norm(in_camera)
                ratios.append(metric / depth)
            if ratios:
                scales[camera_id] = float(np.median(ratios))
        for camera_id in self.all_camera_ids():
            if camera_id not in scales:
                same_group = [scales[c] for c in self.group_of(camera_id).camera_ids if c in scales]
                scales[camera_id] = float(np.median(same_group)) if same_group else 1.0
                self.bundle.warnings.append(f"{camera_id}: no click on valid depth: its depth scale is borrowed")
        return scales

    def _model_depth(self, camera_id: str, pixel: tuple[float, float]) -> float | None:
        """The model's depth under a click (radial for ERP, planar z for perspective), or None
        outside the image / on an invalid pixel."""
        group = self.group_of(camera_id)
        index = group.index_of(camera_id)
        u, v = group.records[index].source_to_output_pixel([pixel])[0]
        row, column = int(np.floor(v)), int(np.floor(u))
        if not (0 <= row < group.depth.shape[1] and 0 <= column < group.depth.shape[2]):
            return None
        if not group.valid[index][row, column]:
            return None
        return float(group.depth[index][row, column])

    def _point_from_depth(self, camera_id: str, pixel: tuple[float, float]) -> np.ndarray | None:
        """A click seen by one camera only → world point (metres) from that camera's depth map,
        scaled by the solve. Less precise than a point the solve placed."""
        depth = self._model_depth(camera_id, pixel)
        if depth is None:
            return None
        metric = depth * self.bundle.depth_to_metres[camera_id]
        ray = self.ray_of(camera_id, pixel)
        group = self.group_of(camera_id)
        in_camera = ray * (metric / ray[2] if group.projections[group.index_of(camera_id)] == "perspective" else metric)
        pose = self.bundle.camera_to_world[camera_id]
        return pose[:3, :3] @ in_camera + pose[:3, 3]

    def level_from_floor_points(self, labels: list[str], clicks: list[PointClick]
                                ) -> tuple[maths.PlaneCandidate | str, list[str]]:
        """The floor through the ticked points. A point the solve placed is used as solved; one
        clicked in a single camera takes its position from that camera's depth. Returns the plane
        (or why not) and one line per ticked point saying how it was used."""
        if self.bundle is None:
            return "solve first", []
        by_label = self.clicks_by_label(clicks)
        points, notes = [], []
        for label in labels:
            seen = by_label.get(label, {})
            if label in self.bundle.points:
                points.append(self.bundle.points[label])
                notes.append(f"{label}: solved position ({len(seen)} cameras)")
                continue
            from_depth = next(((c, p) for c, p in ((c, self._point_from_depth(c, seen[c])) for c in seen)
                               if p is not None), None)
            if from_depth is None:
                notes.append(f"{label}: ignored ({'no clicks' if not seen else 'no valid depth under its click'})")
                continue
            points.append(from_depth[1])
            notes.append(f"{label}: from {from_depth[0]}'s depth (less precise: click it in a 2nd camera to improve)")
        if len(points) < 3:
            return "tick at least 3 usable points that lie on the floor", notes
        points = np.array(points)
        usable, problems = maths.point_configuration_problems(points)
        if not usable:
            return "; ".join(problems), notes
        normal, offset = maths.orient_plane(*maths.fit_plane(points), self.up_hint())
        centres = np.array([p[:3, 3] for p in self.bundle.camera_to_world.values()])
        plane = maths.PlaneCandidate(normal, offset, len(points), bool(np.all(centres @ normal + offset > 0)), "points")
        return plane, notes

    # ── rig.json ──
    def write_rig(self) -> CameraRig:
        if self.bundle is None and self.ottica is not None and self.alignment is None:
            raise ValueError("solve first")
        if self.floor is None:
            raise ValueError("choose the floor first")
        if self.bundle is not None:
            k = 1.0
            origin_pose = self.bundle.camera_to_world[self.origin_camera_id]
            origin_metric = origin_pose[:3, 3].copy()
        else:
            k = self._require_scale()
            origin_pose = self.reference.camera_to_world[self.reference.index_of(self.origin_camera_id)]
            origin_metric = k * origin_pose[:3, 3]
        levelling = maths.levelling_rotation(self.floor.normal, origin_pose[:3, 2])
        floor_z = float(-self.floor.offset - self.floor.normal @ origin_metric)

        folder = self.session.alignment_folder()
        masks_folder = folder / "valid_masks"
        masks_folder.mkdir(parents=True, exist_ok=True)
        entries, cloud_points, cloud_colours = [], [], []
        for group in (self.reference, self.ottica):
            if group is None:
                continue
            sim3 = self._sim3() if group is self.ottica else (1.0, np.eye(3), np.zeros(3))
            for index, camera_id in enumerate(group.camera_ids):
                settings = self.settings[camera_id]
                if self.bundle is not None:
                    to_metres = self.bundle.depth_to_metres[camera_id]
                    pose = maths.compose_world_pose(self.bundle.camera_to_world[camera_id], 1.0, np.eye(3), np.zeros(3),
                                                    1.0, levelling, origin_metric)
                else:
                    to_metres = k * sim3[0]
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
                    intrinsics = {key: self.intrinsics_of(camera_id)[key] for key in ("fx", "fy", "cx", "cy", "source")}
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

        if self.bundle is not None:
            return self._write_bundle_rig(entries, floor_z, levelling, origin_metric)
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

    def _write_bundle_rig(self, entries, floor_z, levelling, origin_metric) -> CameraRig:
        b = self.bundle
        alignment = {
            "method": "bundle_adjustment",
            "levelling_rotation": levelling, "origin_metric": origin_metric,
            "floor": {"normal": self.floor.normal, "offset": self.floor.offset, "source": self.floor.source},
            "mismatch_by_camera_px": b.mismatch_by_camera,
            "position_uncertainty_cm": b.position_uncertainty_cm, "rotation_uncertainty_deg": b.rotation_uncertainty_deg,
            "depth_to_metres": b.depth_to_metres,
            "measurement_deviations_pct": b.deviation_by_measurement, "check_passed": b.check_passed,
        }
        rig = CameraRig(session_id=self.session.session_id, floor_z=floor_z, reference_camera_id=self.origin_camera_id,
                        cameras=entries, alignment=alignment)
        report = {
            "created": datetime.now().isoformat(timespec="seconds"),
            "method": "bundle_adjustment",
            "clicks": len(b.mismatch_by_click), "points": len(b.points),
            "mismatch_by_click_px": {f"{label} {camera}": value for (label, camera), value in b.mismatch_by_click.items()},
            "mismatch_by_camera_px": b.mismatch_by_camera, "noise_px": b.noise_px,
            "position_uncertainty_cm": b.position_uncertainty_cm, "rotation_uncertainty_deg": b.rotation_uncertainty_deg,
            "depth_to_metres": b.depth_to_metres,
            "focal_scale_from_clicks": dict(self.focal_scale), "focal_suggestions_px": b.focal_suggestions,
            "measurements": [asdict(m) for m in self.measurements],
            "measurement_deviations_pct": b.deviation_by_measurement, "check_passed": b.check_passed,
            "warnings": b.warnings, "floor_z": floor_z,
            "camera_centres_world": {e.camera_id: np.round(e.camera_to_world[:3, 3], 4).tolist() for e in entries},
        }
        (self.session.alignment_folder() / "report.json").write_text(
            json.dumps(report, indent=2, default=_json_default), encoding="utf-8")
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
