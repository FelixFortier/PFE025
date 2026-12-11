"""2.6: alignment by bundle adjustment (pipeline_plan.md, decision 2026-12-11).

On the synthetic room of test_alignment: insta_2 is placed 2° and 15 cm off by "PanoVGGT"; every
point is clicked in every camera that sees it; the adjustment must give back the true rig.
"""
import numpy as np
import pytest

from pose_calibration import bundle_adjustment as ba
from pose_calibration.alignment_step import PointClick, RigAlignmentStep, TapeMeasurement, duplicate_tapes
from test_alignment import CAMERAS, OTTICA_UNIT, POINTS, REFERENCE_UNIT, project_to_source, room  # noqa: F401

EXTRA_POINTS = {   # more points on the far wall, floor and side walls, so each Ottica sees 6+
    "Q1": np.array([-3.0, 6.0, 0.6]), "Q2": np.array([0.0, 6.0, 0.4]), "Q3": np.array([3.0, 6.0, 2.0]),
    "Q4": np.array([-1.0, 1.0, 0.0]), "Q5": np.array([1.5, 4.5, 0.0]), "Q6": np.array([-4.0, 5.0, 0.5]),
    "Q7": np.array([4.0, 1.5, 1.8]), "Q8": np.array([-2.5, -1.0, 0.0]),
}


def all_clicks():
    clicks = []
    for label, point in {**POINTS, **EXTRA_POINTS}.items():
        for camera_id in CAMERAS:
            pixel = project_to_source(camera_id, point)
            if pixel is not None:
                clicks.append(PointClick(label, camera_id, tuple(pixel)))
    return clicks


def test_bundle_adjustment_recovers_the_true_rig(room):
    session, settings = room
    step = RigAlignmentStep(session, settings)
    # PanoVGGT's mistake inside the panorama group, which a Sim3 could never fix
    wrong = step.reference.camera_to_world[1]
    wrong[:3, :3] = wrong[:3, :3] @ ba.rotation_from_vector(np.radians([1.2, -1.0, 1.2]))
    wrong[:3, 3] += np.array([0.09, -0.05, 0.06])               # ≈ 0.11 unit ≈ 19 cm
    clicks = all_clicks()
    for camera_id in ("ottica_1", "ottica_2"):
        assert sum(c.camera_id == camera_id for c in clicks) >= 6, camera_id

    # guides: a point not clicked yet in insta_1 is shown near where it is
    without = [c for c in clicks if not (c.point_label == "P1" and c.camera_id == "insta_1")]
    guide = step.guides(without)[("P1", "insta_1")]
    assert np.linalg.norm(np.subtract(guide, project_to_source("insta_1", POINTS["P1"]))) < 30

    insta_distance = float(np.linalg.norm(CAMERAS["insta_1"][:3, 3] - CAMERAS["insta_2"][:3, 3]))
    lens_distance = float(np.linalg.norm(CAMERAS["ottica_1"][:3, 3] - CAMERAS["insta_1"][:3, 3]))
    measurements = [TapeMeasurement("cameras", "insta_1", "insta_2", insta_distance, "fit"),
                    TapeMeasurement("points", "P1", "P3", float(np.linalg.norm(POINTS["P1"] - POINTS["P3"])), "check"),
                    TapeMeasurement("cameras", "ottica_1", "insta_1", lens_distance, "check")]
    result = step.solve(clicks, measurements)
    assert result.check_passed, result.deviation_by_measurement
    assert max(result.mismatch_by_camera.values()) < 0.05
    # predicted for 1 px clicks; this test room is coarse (1 px = 0.35° on the Instas), so ~ cm
    assert result.position_uncertainty_cm["insta_1"] == 0.0
    assert all(0 < result.position_uncertainty_cm[c] < POSITION_OK_CM for c in ("insta_2", "ottica_1", "ottica_2"))
    assert not any("wrong spot" in w for w in result.warnings), result.warnings

    floor_labels = [label for label, p in {**POINTS, **EXTRA_POINTS}.items() if p[2] == 0.0]
    step.save_clicks(clicks, floor_labels + ["GONE"])     # a tick left on a deleted point
    assert step.load_clicks() == (clicks, floor_labels)
    plane, notes = step.level_from_floor_points(floor_labels, clicks)
    assert not isinstance(plane, str) and plane.below_cameras
    assert all("solved position" in n for n in notes), notes

    # floor points clicked in ONE camera only: placed from that camera's depth (true here), same plane
    single = [c for c in clicks if c.point_label not in floor_labels] + [PointClick(f"F{i}", "insta_1", pixel) for i, pixel in
              enumerate([project_to_source("insta_1", q) for q in ([2.0, 1.0, 0.0], [-1.5, 3.0, 0.0], [1.0, -2.5, 0.0])])]
    single_plane, notes = step.level_from_floor_points(["F0", "F1", "F2", "GONE"], single)
    assert any("from insta_1's depth" in n for n in notes) and any("GONE: ignored (no clicks)" in n for n in notes)
    assert np.degrees(np.arccos(min(1.0, single_plane.normal @ plane.normal))) < 0.5
    assert abs(single_plane.offset - plane.offset) < 0.03
    assert step.level_floor(plane) == []

    rig = step.write_rig()
    origin = CAMERAS["insta_1"][:3, 3]
    for camera_id, truth in CAMERAS.items():
        entry = rig.entry(camera_id)
        assert np.linalg.norm(entry.camera_to_world[:3, 3] - (truth[:3, 3] - origin)) < 0.01, camera_id
        assert ba.rotation_angle_deg(entry.camera_to_world[:3, :3], truth[:3, :3]) < 0.1, camera_id
    assert abs(rig.floor_z - (-origin[2])) < 0.005
    assert np.isclose(rig.entry("ottica_1").depth_reference.to_metres, OTTICA_UNIT, rtol=0.01)
    assert np.isclose(rig.entry("insta_2").depth_reference.to_metres, REFERENCE_UNIT, rtol=0.01)
    assert rig.alignment["method"] == "bundle_adjustment"


POSITION_OK_CM = 15.0


def _synthetic(points, rng, start_error_deg=2.0):
    """3 panoramas, points given; perfect rays; start poses knocked off."""
    centres = np.array([[0, 0, 1.6], [3.2, 2.3, 1.7], [-4.0, 3.9, 1.6]])
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, :3, 3] = centres
    observations = []
    for p_index, p in enumerate(points):
        for c_index, c in enumerate(centres):
            ray = p - c
            observations.append(ba.Observation(c_index, p_index, ray / np.linalg.norm(ray), 2 * np.pi / 3840))
    start = poses.copy()
    for i in (1, 2):
        start[i, :3, :3] = ba.rotation_from_vector(np.radians(start_error_deg) * rng.normal(size=3) / np.sqrt(3))
        start[i, :3, 3] += rng.normal(0, 0.1, 3)
    distance = [ba.DistanceConstraint("cameras", 0, 1, float(np.linalg.norm(centres[0] - centres[1])))]
    return poses, start, observations, distance


def test_one_wall_is_flagged_as_badly_determined_and_a_wrong_click_stands_out():
    rng = np.random.default_rng(0)
    spread = np.array([[-5, y, z] for y in (-2, 2, 6) for z in (0.3, 2.7)] + [[x, 6, 1.5] for x in (-2, 2)]
                      + [[4, y, 1.0] for y in (-2, 3)] + [[0, 2, 0.0], [1, -2, 3.0]], float)
    one_wall = np.array([[-5, y, z] for y in (-2, 0, 2, 4, 6) for z in (0.3, 1.5, 2.7)], float)
    truth, start, observations, distance = _synthetic(spread, rng)
    good = ba.bundle_adjust(start, spread + rng.normal(0, 0.2, spread.shape), observations, distance, 0)
    assert np.allclose(good.camera_to_world[:, :3, 3], truth[:, :3, 3], atol=1e-4)
    _, start_w, observations_w, distance_w = _synthetic(one_wall, rng)
    flat = ba.bundle_adjust(start_w, one_wall + rng.normal(0, 0.2, one_wall.shape), observations_w, distance_w, 0)
    assert flat.position_uncertainty_m.max() > 4 * good.position_uncertainty_m.max()

    observations[5].ray = ba.rotation_from_vector(np.radians([0, 2.0, 0])) @ observations[5].ray   # ≈ 21 px off
    spoiled = ba.bundle_adjust(start, spread, observations, distance, 0)
    # with 3 views per point most of the error moves the point and the poses
    assert spoiled.mismatch_px[5] < 3          # the raw mismatch hides it…
    assert int(np.argmax(spoiled.standardised_mismatch)) == 5 and spoiled.standardised_mismatch[5] > 3   # …this doesn't


def test_pose_from_rays_and_triangulate():
    rng = np.random.default_rng(1)
    points = rng.uniform(-3, 3, (8, 3)) + [0, 0, 8]
    pose = np.eye(4)
    pose[:3, :3] = ba.rotation_from_vector(np.array([0.1, -0.2, 0.05]))
    pose[:3, 3] = [0.3, -0.1, 0.5]
    rays = (points - pose[:3, 3]) @ pose[:3, :3]
    found = ba.pose_from_rays(points, rays)
    assert np.allclose(found, pose, atol=1e-6)
    point = ba.triangulate(np.array([[0, 0, 0], [1, 0, 0.0]]), np.array([[1, 1, 0], [0, 1, 0.0]]))
    assert np.allclose(point, [1, 1, 0])
    assert ba.pose_from_rays(points[:3], rays[:3]) is None


def test_solve_explains_what_is_missing(room):
    session, settings = room
    step = RigAlignmentStep(session, settings)
    insta_only = [c for c in all_clicks() if c.camera_id.startswith("insta")]
    with pytest.raises(ValueError, match="ottica_1.*needs\\s+4"):
        step.solve(insta_only, [TapeMeasurement("cameras", "insta_1", "insta_2", 4.0, "fit")])
    with pytest.raises(ValueError, match="fit"):
        step.solve(all_clicks(), [])


def test_reversed_or_repeated_tapes_are_flagged():
    tapes = [TapeMeasurement("points", "P11", "P12", 8.0, "fit"), TapeMeasurement("points", "P12", "P11", 8.0, "check"),
             TapeMeasurement("cameras", "P11", "P12", 8.0, "fit"), TapeMeasurement("points", "P3", "P3", 1.0, "fit"),
             TapeMeasurement("points", "", "", 1.0, "fit")]
    problems = duplicate_tapes(tapes)
    assert problems == ["row 2: P12–P11 is already measured in row 1", "row 4: P3–P3 measures P3 to itself"]


def test_a_wrong_fit_tape_is_caught_by_solving_without_it(room):
    session, settings = room
    step = RigAlignmentStep(session, settings)
    first, second, third, fourth = list(POINTS)[:4]
    def true(a, b):
        return float(np.linalg.norm(POINTS[a] - POINTS[b]))
    insta_distance = float(np.linalg.norm(CAMERAS["insta_1"][:3, 3] - CAMERAS["insta_2"][:3, 3]))
    wrong = TapeMeasurement("points", third, fourth, 0.65 * true(third, fourth), "fit")      # like P17–P14
    measurements = [TapeMeasurement("cameras", "insta_1", "insta_2", insta_distance, "fit"),
                    TapeMeasurement("points", first, second, true(first, second), "fit"), wrong]
    result = step.solve(all_clicks(), measurements)
    flagged = [w for w in result.warnings if "the clicks and the other tapes say" in w]
    assert len(flagged) == 1 and flagged[0].startswith(f"tape {wrong.name}:"), flagged
    assert abs(result.tape_from_clicks[wrong.name] / true(third, fourth) - 1) < 0.03


def test_a_wrong_ottica_focal_length_is_suggested_and_can_be_accepted(room):
    session, settings = room
    step = RigAlignmentStep(session, settings)
    true_fx = step.ottica.intrinsics_full["ottica_1"]["fx"]
    step.ottica.intrinsics_full["ottica_1"]["fx"] *= 0.92          # a lens profile 8 % short, like the real one
    step.ottica.intrinsics_full["ottica_1"]["fy"] *= 0.92
    insta_distance = float(np.linalg.norm(CAMERAS["insta_1"][:3, 3] - CAMERAS["insta_2"][:3, 3]))
    first, second = list(POINTS)[:2]
    measurements = [TapeMeasurement("cameras", "insta_1", "insta_2", insta_distance, "fit"),
                    TapeMeasurement("points", first, second, float(np.linalg.norm(POINTS[first] - POINTS[second])), "fit")]
    clicks = all_clicks()          # the true pixels: only a longer focal length makes them meet
    result = step.solve(clicks, measurements)
    assert list(result.focal_suggestions) == ["ottica_1"], result.focal_suggestions
    used, wanted, sd = result.focal_suggestions["ottica_1"]
    assert abs(wanted / true_fx - 1) < 0.005 and sd < 0.03 * true_fx           # ± assumes 1 px clicks at least

    step.accept_focal_lengths({"ottica_1": wanted})
    step.save_clicks(clicks, [])
    reopened = RigAlignmentStep(session, settings)
    assert reopened.load_clicks()[0] == clicks and reopened.focal_scale == step.focal_scale     # kept in picks.json
    assert abs(step.focal_scale["ottica_1"] * 0.92 - 1) < 0.005
    again = step.solve(clicks, measurements)
    assert again.focal_suggestions == {} and again.mismatch_by_camera["ottica_1"] < 0.5
    assert abs(step.intrinsics_of("ottica_1")["fx"] / true_fx - 1) < 0.005
    step.reset_focal_lengths()
    assert step.intrinsics_of("ottica_1")["fx"] == step.ottica.intrinsics_full["ottica_1"]["fx"]
