"""Phase 2.2: PoseDepthEstimationStep / GroupEstimation, with fake PanoVGGT and VGGT programs
(same output formats as the real ones; the real models are run in the live check)."""
import json
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np

from intrinsics.intrinsics_profile import profile_from_field_of_view
from models.model_adapters import PanoVGGTAdapter, VGGTAdapter
from models.model_environment import ModelEnvironmentSettings
from pose_calibration.estimation_step import (LENS_PROFILE_HOW_TO, GroupEstimation, PoseDepthEstimationStep,
                                              check_group_estimation)
from pose_calibration.session_folder import PoseCalibrationSessionFolder
from shared.camera_settings import CameraSettings
from shared.external_tool_runner import ExternalToolRunner
from shared.geometry import depth_to_camera_points, transform_points, unproject_erp


class Progress:
    def __init__(self):
        self.lines = []

    def __call__(self, pct, msg):
        self.lines.append(msg)

    def log(self, line):
        self.lines.append(line)


FAKE_PANOVGGT = """
    import argparse, os, numpy as np
    p = argparse.ArgumentParser(); p.add_argument("--checkpoint"); p.add_argument("--input"); p.add_argument("--output")
    p.add_argument("--resolution", nargs=2, type=int); p.add_argument("--no-ply", action="store_true")
    a = p.parse_args(); h, w = a.resolution
    names = sorted(f for f in os.listdir(a.input) if f.endswith(".png"))
    out = os.path.join(a.output, os.path.basename(a.input)); os.makedirs(out)
    poses = np.stack([np.eye(4, dtype=np.float32) for _ in names]); poses[:, 0, 3] = np.arange(len(names))
    depth = np.full((len(names), h, w, 1), 2.0, np.float32)            # (S,H,W,1) like some PanoVGGT versions
    np.savez_compressed(os.path.join(out, "result.npz"), depth=depth, camera_poses=poses, names=np.array(names),
                        meta_json=np.array("{}"))
"""

FAKE_VGGT = """
    import os, sys, numpy as np
    images, out = sys.argv[1], sys.argv[2]
    names = sorted(f for f in os.listdir(images) if f.endswith(".png"))
    extr = np.stack([np.eye(3, 4) for _ in names]).astype(np.float32); extr[:, 0, 3] = -0.5 * np.arange(len(names))
    K = np.stack([np.array([[FOCAL * (1 + 0.3 * i), 0, 259], [0, FOCAL * (1 + 0.3 * i), 147], [0, 0, 1]], np.float32)
                  for i in range(len(names))])
    np.savez_compressed(os.path.join(out, "prediction.npz"), names=np.array(names), extrinsic=extr, intrinsic=K,
                        intrinsic_model_pixels=K, depth=np.full((len(names), 294, 518), 3.0, np.float32),
                        depth_conf=np.ones((len(names), 294, 518), np.float32))
"""


def _environment(tmp_path, name, files):
    repository = tmp_path / name
    for relative, body in files.items():
        path = repository / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(body), encoding="utf-8")
    checkpoint = tmp_path / f"{name}.pt"
    checkpoint.write_bytes(b"x")
    return ModelEnvironmentSettings(name, Path(sys.executable), repository, checkpoint)


def _settings(camera_id, projection, resolution, model, lens_profile=None):
    panorama = projection != "perspective"
    return CameraSettings(camera_id, camera_id, model, "rtsp", projection, resolution, False, None,
                          90.0 if panorama else None, -90.0 if panorama else None, None, lens_profile, None, None)


def _session_with_frames(tmp_path, settings):
    session = PoseCalibrationSessionFolder.create(tmp_path / "sessions")
    session.frames_folder().mkdir()
    rng = np.random.default_rng(0)
    captures = {}
    for camera_id, s in settings.items():
        width, height = s.resolution
        image = cv2.GaussianBlur(rng.integers(30, 220, (height, width, 3), dtype=np.uint8), (0, 0), 2)
        cv2.imencode(".png", image)[1].tofile(str(session.frame_path(camera_id)))
        captures[camera_id] = {"preparation_fingerprint": s.preparation_fingerprint(), "resolution": [width, height]}
    session.write_camera_captures(captures)
    return session


def _step(tmp_path, settings, session, focal=200.0):
    panovggt = _environment(tmp_path, "panovggt", {"panovggt_api/__init__.py": "", "panovggt_api/__main__.py": FAKE_PANOVGGT})
    vggt = _environment(tmp_path, "vggt", {"tools/run_vggt.py": FAKE_VGGT.replace("FOCAL", str(focal))})
    return PoseDepthEstimationStep(session, settings, {"panorama": PanoVGGTAdapter(panovggt), "ottica": VGGTAdapter(vggt)},
                                   ExternalToolRunner())


def test_estimate_both_groups_writes_and_reloads(tmp_path):
    settings = {"insta_1": _settings("insta_1", "equirect", (640, 320), "Insta"),
                "insta_2": _settings("insta_2", "equirect", (640, 320), "Insta"),
                "ottica_1": _settings("ottica_1", "perspective", (1280, 720), "Ottica"),
                "ottica_2": _settings("ottica_2", "perspective", (1280, 720), "Ottica")}
    session = _session_with_frames(tmp_path, settings)
    step = _step(tmp_path, settings, session)
    assert step.camera_groups() == {"panorama": ["insta_1", "insta_2"], "ottica": ["ottica_1", "ottica_2"]}
    warnings = step.run_all(Progress())
    assert session.completed_steps() == ["capture", "estimate"]

    panorama = GroupEstimation.load(session.estimation_folder(), "panorama")
    assert panorama.depth.shape == (2, 518, 1036) and panorama.images.shape == (2, 518, 1036, 3)
    assert panorama.depth_kind == "radial" and panorama.valid.all() and panorama.intrinsics_model == {}
    assert np.allclose(panorama.camera_to_world[1][:3, 3], [1, 0, 0])

    ottica = GroupEstimation.load(session.estimation_folder(), "ottica")
    assert ottica.depth.shape == (2, 294, 518) and ottica.depth_kind == "planar"
    assert ottica.intrinsics_model["ottica_1"] == {"fx": 200.0, "fy": 200.0, "cx": 259.0, "cy": 147.0}
    full = ottica.intrinsics_full["ottica_1"]
    assert full["source"] == "vggt" and np.isclose(full["fx"], 200 * 1268 / 518) and (full["cx"], full["cy"]) == (640, 360)
    assert np.allclose(ottica.camera_to_world[1][:3, 3], [0.5, 0, 0])           # world→camera t = −0.5 inverted
    assert ottica.confidence.shape == (2, 294, 518)
    # the clock-free fake frames have no timestamp box; each Ottica warns once about its missing lens profile
    assert sum(LENS_PROFILE_HOW_TO in w for w in warnings) == 2
    assert any("Ottica: VGGT's focal lengths differ" in w for w in warnings)        # 200 vs 260 px (model grid)

    report = json.loads(session.estimation_report_path().read_text(encoding="utf-8"))
    assert report["groups"]["panorama"]["median_depth"] == [2.0, 2.0]
    assert report["groups"]["ottica"]["model_size"] == [518, 294]


def test_a_lens_profile_is_used_for_the_full_frame_intrinsics(tmp_path):
    profile = profile_from_field_of_view("ottica_1", (1280, 720), 90.0)          # fx = 640
    profile_path = tmp_path / "ottica_1.json"
    profile.save(profile_path)
    settings = {"insta_1": _settings("insta_1", "equirect", (640, 320), "Insta"),
                "ottica_1": _settings("ottica_1", "perspective", (1280, 720), "Ottica", profile_path)}
    session = _session_with_frames(tmp_path, settings)
    warnings = _step(tmp_path, settings, session, focal=200.0).run_all(Progress())
    ottica = GroupEstimation.load(session.estimation_folder(), "ottica")
    full = ottica.intrinsics_full["ottica_1"]
    assert full["source"] == "field_of_view" and np.isclose(full["fx"], 640.0)
    assert np.isclose(full["vggt_fx"], 200 * 1268 / 518)
    assert ottica.intrinsics_model["ottica_1"]["fx"] == 200.0                     # group points still use VGGT's
    assert not any(LENS_PROFILE_HOW_TO in w for w in warnings)
    assert any("differs from the lens profile" in w and "zoom" in w for w in warnings)   # 490 vs 640 px


def test_session_checks_warn_without_blocking(tmp_path):
    settings = {"insta_1": _settings("insta_1", "equirect", (640, 320), "Insta")}
    session = _session_with_frames(tmp_path, settings)
    session.write_camera_captures({"gone": {"preparation_fingerprint": "x"}})
    changed = {"insta_1": _settings("insta_1", "equirect", (640, 320), "Insta")}
    changed["insta_1"] = CameraSettings(*[getattr(settings["insta_1"], f) for f in
                                          ("camera_id", "name", "model", "protocol", "projection", "resolution")],
                                        True, None, 90.0, -90.0, None, None, None, None)     # flip turned on
    warnings = _step(tmp_path, changed, session).check_session()
    assert any("gone: captured but no longer in config.json" in w for w in warnings)
    assert any("insta_1: the camera's config" in w for w in warnings)


def test_group_checks_catch_bad_rotation_and_depth():
    camera_to_world = np.stack([np.eye(4), np.diag([1.0, 1.0, -1.0, 1.0])])     # the second one is a mirror
    depth = np.ones((2, 4, 8), np.float32)
    depth[0, :2] = -1                                                             # half the pixels negative
    estimation = GroupEstimation("panorama", ["a", "b"], ["equirect", "equirect"], camera_to_world, depth,
                                 np.ones((2, 4, 8), bool), np.zeros((2, 4, 8, 3), np.uint8), None, [], [None, None])
    warnings = check_group_estimation(estimation, {})
    assert any("b: the estimated rotation is not a proper rotation" in w for w in warnings)
    assert any("a: depth <= 0 or missing on 50.0%" in w for w in warnings)


def test_depth_to_points_follows_the_conventions():
    # equirect: radial depth along the ray of each pixel centre
    depth = np.full((4, 8), 2.0)
    points = depth_to_camera_points(depth, "equirect")
    assert np.allclose(points[1, 5], 2.0 * unproject_erp([[5.5, 1.5]], 8, 4)[0])
    assert np.allclose(np.linalg.norm(points, axis=2), 2.0)
    # perspective: planar depth; the principal point pixel looks straight ahead
    depth = np.full((4, 6), 3.0)
    points = depth_to_camera_points(depth, "perspective", {"fx": 2.0, "fy": 2.0, "cx": 3.0, "cy": 2.0})
    assert np.allclose(points[..., 2], 3.0)
    assert np.allclose(points[0, 0], [(0.5 - 3) / 2 * 3, (0.5 - 2) / 2 * 3, 3])
    camera_to_world = np.eye(4)
    camera_to_world[:3, 3] = [1, 2, 3]
    assert np.allclose(transform_points(points, camera_to_world)[0, 0], points[0, 0] + [1, 2, 3])
