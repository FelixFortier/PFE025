"""Phase 2.3: alignment maths + RigAlignmentStep on a synthetic box room with known camera poses.

The room (8 × 12 × 3 m, floor z = 0) is ray-cast into depth maps for 2 panoramas and 2 perspective
cameras. As with the real models, each group is expressed in the frame of its first camera and in
its own arbitrary unit (reference: metres / 1.7, Ottica: metres / 0.6). Clicking, Sim3, tape scale,
floor search, levelling and rig.json must give back the true poses.
"""
import json

import cv2
import numpy as np
import pytest

from pose_calibration import alignment_maths as maths
from pose_calibration.alignment_step import RigAlignmentStep, TapeMeasurement
from pose_calibration.estimation_step import GroupEstimation
from pose_calibration.session_folder import PoseCalibrationSessionFolder
from shared.camera_rig import CameraRig
from shared.camera_settings import CameraSettings
from shared.geometry import unproject_erp, unproject_perspective
from shared.image_preparation import ImagePreparationRecord

ROOM_MIN, ROOM_MAX = np.array([-4.0, -6.0, 0.0]), np.array([4.0, 6.0, 3.0])
REFERENCE_UNIT, OTTICA_UNIT = 1.7, 0.6           # metres per group unit (unknown to the code)
ERP_MODEL, ERP_SOURCE = (512, 256), (1024, 512)
PERSPECTIVE_MODEL, PERSPECTIVE_SOURCE = (320, 180), (640, 360)
MODEL_INTRINSICS = {"fx": 200.0, "fy": 200.0, "cx": 160.0, "cy": 90.0}


def rotation_looking(yaw_deg, pitch_deg=0.0, roll_deg=0.0):
    """Camera→world rotation (OpenCV camera axes) for a camera with this heading (yaw from world +x
    towards +y), pitch (down positive) and roll; world: x forward, y left, z up."""
    yaw, pitch, roll = np.radians([yaw_deg, pitch_deg, roll_deg])
    forward = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    right = np.cross(down, forward)
    base = np.stack([right, down, forward], axis=1)                       # columns = camera x, y, z in world
    pitch_matrix = cv2.Rodrigues(np.array([pitch, 0, 0]))[0]              # about camera x: positive = look down
    roll_matrix = cv2.Rodrigues(np.array([0, 0, roll]))[0]
    return base @ pitch_matrix.T @ roll_matrix


def pose(centre, rotation):
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, centre
    return matrix


CAMERAS = {    # world poses (truth)
    "insta_1": pose([0.3, 0.2, 1.5], rotation_looking(0, 2, -1)),
    "insta_2": pose([-2.0, 3.0, 1.4], rotation_looking(40, -1, 1.5)),
    "ottica_1": pose([-3.5, -5.5, 2.6], rotation_looking(70, 22)),
    "ottica_2": pose([3.4, -5.4, 2.5], rotation_looking(110, 20)),
}


def box_distance(origins, directions):
    """Distance along each ray (from inside the box) to the box walls."""
    with np.errstate(divide="ignore", invalid="ignore"):
        to_max = (ROOM_MAX - origins) / directions
        to_min = (ROOM_MIN - origins) / directions
    exits = np.where(directions > 0, to_max, np.where(directions < 0, to_min, np.inf))
    return exits.min(axis=1)


def render_group(name, camera_ids, unit):
    first = np.linalg.inv(CAMERAS[camera_ids[0]])                 # the group's frame = its first camera
    poses, depths, records, intrinsics_model, intrinsics_full, projections, lat_ranges = [], [], [], {}, {}, [], []
    for camera_id in camera_ids:
        truth = CAMERAS[camera_id]
        if name == "panorama":
            (w, h), source = ERP_MODEL, ERP_SOURCE
            u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
            rays = unproject_erp(np.stack([u.ravel(), v.ravel()], 1), w, h)
            distance = box_distance(np.tile(truth[:3, 3], (len(rays), 1)), rays @ truth[:3, :3].T)
            depth = distance                                          # radial
            projections.append("equirect"); lat_ranges.append((90.0, -90.0))
        else:
            (w, h), source = PERSPECTIVE_MODEL, PERSPECTIVE_SOURCE
            u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
            rays = unproject_perspective(np.stack([u.ravel(), v.ravel()], 1), MODEL_INTRINSICS)
            lengths = np.linalg.norm(rays, axis=1)
            distance = box_distance(np.tile(truth[:3, 3], (len(rays), 1)), (rays / lengths[:, None]) @ truth[:3, :3].T)
            depth = distance / lengths                                # planar
            projections.append("perspective"); lat_ranges.append(None)
            intrinsics_model[camera_id] = dict(MODEL_INTRINSICS)
            intrinsics_full[camera_id] = {"fx": 400.0, "fy": 400.0, "cx": 320.0, "cy": 180.0, "source": "vggt",
                                          "vggt_fx": 400.0, "vggt_fy": 400.0}
        group_pose = first @ truth
        group_pose[:3, 3] /= unit
        poses.append(group_pose)
        depths.append((depth / unit).reshape(h, w).astype(np.float32))
        records.append(ImagePreparationRecord(camera_id, source, None, (0, 0) + source, (w, h),
                                              source[0] / w, source[1] / h, False))
    depth = np.stack(depths)
    rng = np.random.default_rng(1)
    images = rng.integers(0, 255, depth.shape + (3,), dtype=np.uint8)
    return GroupEstimation(name, list(camera_ids), projections, np.stack(poses), depth, np.ones(depth.shape, bool),
                           images, None, records, lat_ranges, intrinsics_model, intrinsics_full)


def settings_for(camera_id):
    panorama = camera_id.startswith("insta")
    size = ERP_SOURCE if panorama else PERSPECTIVE_SOURCE
    return CameraSettings(camera_id, camera_id, "Insta" if panorama else "Ottica", "rtsp",
                          "equirect" if panorama else "perspective", size, False, None,
                          90.0 if panorama else None, -90.0 if panorama else None, None, None, None, None)


@pytest.fixture
def room(tmp_path):
    session = PoseCalibrationSessionFolder.create(tmp_path)
    session.frames_folder().mkdir()
    settings = {camera_id: settings_for(camera_id) for camera_id in CAMERAS}
    for camera_id, s in settings.items():
        image = np.full((s.resolution[1], s.resolution[0], 3), 128, np.uint8)
        cv2.imencode(".png", image)[1].tofile(str(session.frame_path(camera_id)))
    render_group("panorama", ["insta_1", "insta_2"], REFERENCE_UNIT).save(session.estimation_folder())
    render_group("ottica", ["ottica_1", "ottica_2"], OTTICA_UNIT).save(session.estimation_folder())
    return session, settings


def project_to_source(camera_id, world_point):
    """The full-resolution pixel (pixel centres) where a world point appears, or None."""
    truth = CAMERAS[camera_id]
    camera = truth[:3, :3].T @ (world_point - truth[:3, 3])
    if camera_id.startswith("insta"):
        longitude = np.arctan2(camera[0], camera[2])
        latitude = np.arcsin(-camera[1] / np.linalg.norm(camera))
        return ((longitude / (2 * np.pi) + 0.5) * ERP_SOURCE[0], (0.5 - latitude / np.pi) * ERP_SOURCE[1])
    if camera[2] <= 0:
        return None
    u = (MODEL_INTRINSICS["fx"] * camera[0] / camera[2] + MODEL_INTRINSICS["cx"]) * 2
    v = (MODEL_INTRINSICS["fy"] * camera[1] / camera[2] + MODEL_INTRINSICS["cy"]) * 2
    margin = 20
    return (u, v) if margin < u < PERSPECTIVE_SOURCE[0] - margin and margin < v < PERSPECTIVE_SOURCE[1] - margin else None


POINTS = {   # on walls, floor and ceiling, away from the room edges
    "P1": np.array([1.5, 6.0, 1.2]), "P2": np.array([-2.0, 6.0, 2.2]), "P3": np.array([0.5, 2.0, 0.0]),
    "P4": np.array([-1.5, 4.0, 0.0]), "P5": np.array([4.0, 3.5, 1.0]), "P6": np.array([-4.0, 3.0, 1.6]),
    "P7": np.array([4.0, 5.0, 2.6]), "P8": np.array([2.5, 0.5, 0.0]),
}


def make_picks(step):
    reference, ottica = [], []
    for label, point in POINTS.items():
        pick = step.point_from_click(label, "insta_2", project_to_source("insta_2", point))
        assert not isinstance(pick, str), (label, pick)
        reference.append(pick)
        camera_id = next(c for c in ("ottica_1", "ottica_2") if project_to_source(c, point) is not None)
        pick = step.point_from_click(label, camera_id, project_to_source(camera_id, point))
        assert not isinstance(pick, str), (label, pick)
        ottica.append(pick)
    return reference, ottica


def test_full_alignment_recovers_the_true_rig(room):
    session, settings = room
    step = RigAlignmentStep(session, settings)
    assert step.origin_camera_id == "insta_1"
    reference_picks, ottica_picks = make_picks(step)
    # a click gives back the world point (in reference units, frame of insta_1)
    first = np.linalg.inv(CAMERAS["insta_1"])
    expected = (first[:3, :3] @ POINTS["P1"] + first[:3, 3]) / REFERENCE_UNIT
    assert np.linalg.norm(reference_picks[0].point_group_units - expected) * REFERENCE_UNIT < 0.001

    result = step.align_ottica_group(reference_picks, list(reversed(ottica_picks)))    # order doesn't matter
    assert np.isclose(result.scale, OTTICA_UNIT / REFERENCE_UNIT, rtol=0.001)
    assert max(result.residuals_by_label.values()) < 0.05 and result.flagged_labels == []
    step.save_picks(reference_picks, ottica_picks)
    assert [p.point_label for p in step.load_picks()[1]] == [p.point_label for p in ottica_picks]

    truth_distance = lambda a, b: float(np.linalg.norm(POINTS[a] - POINTS[b]))   # noqa: E731
    lens_distance = float(np.linalg.norm(CAMERAS["ottica_1"][:3, 3] - CAMERAS["insta_1"][:3, 3]))
    measurements = [TapeMeasurement("points", "P1", "P3", truth_distance("P1", "P3"), "fit"),
                    TapeMeasurement("points", "P2", "P8", truth_distance("P2", "P8"), "fit"),
                    TapeMeasurement("points", "P5", "P6", truth_distance("P5", "P6"), "check"),
                    TapeMeasurement("cameras", "ottica_1", "insta_1", lens_distance, "check")]
    scale = step.apply_metric_scale(measurements)
    assert np.isclose(scale.metres_per_unit, REFERENCE_UNIT, rtol=0.005)
    assert scale.check_passed and scale.warnings == []
    step.save_measurements(measurements)
    assert step.load_measurements() == measurements

    candidates = step.find_floor_candidates()
    floor = candidates[0]
    assert floor.below_cameras and floor.source == "ransac"
    true_up_in_reference = first[:3, :3] @ np.array([0, 0, 1.0])
    assert np.degrees(np.arccos(np.clip(floor.normal @ true_up_in_reference, -1, 1))) < 0.5
    assert step.level_floor(floor) == []

    rig = step.write_rig()
    assert session.completed_steps() == ["alignment"]          # this fixture writes no session.json or estimate.json
    # expected world: origin = insta_1's centre, x = its heading made horizontal (yaw 0 → world x), z up
    origin = CAMERAS["insta_1"][:3, 3]
    for camera_id, truth in CAMERAS.items():
        entry = rig.entry(camera_id)
        assert np.linalg.norm(entry.camera_to_world[:3, 3] - (truth[:3, 3] - origin)) < 0.01, camera_id
        angle = np.degrees(np.arccos(np.clip((np.trace(entry.camera_to_world[:3, :3].T @ truth[:3, :3]) - 1) / 2, -1, 1)))
        assert angle < 0.1, (camera_id, angle)
    assert abs(rig.floor_z - (-origin[2])) < 0.005
    assert np.isclose(rig.entry("ottica_1").depth_reference.to_metres, OTTICA_UNIT, rtol=0.01)
    assert rig.entry("ottica_1").intrinsics["fx"] == 400.0 and rig.entry("insta_1").intrinsics is None
    assert rig.entry("insta_1").texture_resolution == ERP_SOURCE
    loaded = CameraRig.load(session.rig_path())
    assert np.allclose(loaded.entry("ottica_2").camera_to_world, rig.entry("ottica_2").camera_to_world)
    assert (session.alignment_folder() / "merged.ply").stat().st_size > 1000
    assert (session.alignment_folder() / "valid_masks" / "ottica_1.png").is_file()
    report = json.loads((session.alignment_folder() / "report.json").read_text(encoding="utf-8"))
    assert report["picks"] == {"reference": 8, "ottica": 8}

    # the overlay: the reference cloud drawn into ottica_1
    overlay = step.reference_cloud_overlay("ottica_1")
    assert overlay.shape == (PERSPECTIVE_MODEL[1] * 2, PERSPECTIVE_MODEL[0] * 2, 3)


def test_icp_is_kept_only_when_it_helps(room):
    session, settings = room
    step = RigAlignmentStep(session, settings)
    reference_picks, ottica_picks = make_picks(step)
    # spoil one Ottica pick a little: the Sim3 is slightly off, ICP on the clouds should fix it
    ottica_picks[0].point_group_units = ottica_picks[0].point_group_units + np.array([0.15, -0.1, 0.1])
    before = step.align_ottica_group(reference_picks, ottica_picks)
    after = step.refine_with_icp()
    assert after.icp_summary["rms_after"] <= after.icp_summary["rms_before"]
    if after.refined_with_icp:
        assert np.mean(list(after.residuals_by_label.values())) <= np.mean(list(before.residuals_by_label.values())) * 1.001
    else:
        assert any("ICP not kept" in w for w in after.warnings)


def test_clicks_that_are_refused(room):
    session, settings = room
    step = RigAlignmentStep(session, settings)
    assert step.point_from_click("P", "ottica_1", (-5.0, 10.0)) == "outside the image"
    group = step.group_of("insta_1")
    group.valid[0, 100, 100] = False
    assert "no valid depth" in step.point_from_click("P", "insta_1", (201.0, 201.0))
    # the vertical room edge x = 4, y = 6 seen from insta_1: depth jumps across the corner? No: a concave corner is
    # continuous; a real jump is an object edge. Make one: a near box in front of the wall.
    group.depth[0, 120:140, 300:320] = group.depth[0, 120:140, 300:320] * 0.5
    assert "depth edge" in step.point_from_click("P", "insta_1", (2 * 300.5, 2 * 130.5))


def test_mismatched_or_bad_picks_raise(room):
    session, settings = room
    step = RigAlignmentStep(session, settings)
    reference_picks, ottica_picks = make_picks(step)
    with pytest.raises(ValueError, match="same points"):
        step.align_ottica_group(reference_picks, ottica_picks[:-1])
    on_a_line = [step.point_from_click(f"L{i}", "insta_2", project_to_source("insta_2", np.array([x, 6.0, 1.5])))
                 for i, x in enumerate([-1.0, 0.0, 1.0])]
    assert step.check_picks(on_a_line)[0] is False
    with pytest.raises(ValueError, match="apply the tape measurements"):
        step.find_floor_candidates()
    with pytest.raises(ValueError, match="stereo|panorama"):
        step.choose_origin_camera("ottica_1")


# ── maths on their own ──────────────────────────────────────────────────────

def test_umeyama_recovers_a_similarity_and_never_returns_a_mirror():
    rng = np.random.default_rng(0)
    source = rng.normal(size=(20, 3))
    rotation = cv2.Rodrigues(np.array([0.3, -0.5, 1.1]))[0]
    target = 2.5 * source @ rotation.T + [1, 2, 3]
    scale, found_rotation, translation = maths.umeyama_alignment(source, target)
    assert np.isclose(scale, 2.5) and np.allclose(found_rotation, rotation) and np.allclose(translation, [1, 2, 3])
    mirrored = target * np.array([1, 1, -1])
    _, mirror_fit, _ = maths.umeyama_alignment(source, mirrored)
    assert np.isclose(np.linalg.det(mirror_fit), 1.0)                     # a proper rotation, never a reflection


def test_point_configuration_and_scale_and_levelling():
    assert maths.point_configuration_problems(np.zeros((2, 3)))[0] is False
    flat = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.001]], float)
    usable, warnings = maths.point_configuration_problems(flat)
    assert usable and "nearly on one plane" in warnings[0]
    k, median = maths.metric_scale([2.0, 4.4], [1.0, 2.0])
    assert np.isclose(k, np.sqrt(2.0 * 2.2)) and np.isclose(median, 2.1)
    levelling = maths.levelling_rotation(np.array([0, -1.0, 0]), np.array([0.1, 0.2, 1.0]))
    assert np.allclose(levelling @ levelling.T, np.eye(3)) and np.isclose(np.linalg.det(levelling), 1)
    assert np.allclose(levelling @ np.array([0, -1.0, 0]), [0, 0, 1])     # the floor normal becomes z up
    with pytest.raises(ValueError):
        maths.metric_scale([1.0], [0.0])


def test_write_ply_header_and_size(tmp_path):
    path = tmp_path / "cloud.ply"
    maths.write_ply(path, np.zeros((5, 3)), np.zeros((5, 3)))
    data = path.read_bytes()
    assert data.startswith(b"ply\nformat binary_little_endian 1.0\nelement vertex 5\n")
    assert len(data) - data.index(b"end_header\n") - len(b"end_header\n") == 5 * 15
