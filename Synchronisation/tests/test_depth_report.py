"""Block 4, 3.5: report helpers and the whole block end to end with fake models. Test plan U18–U21."""
import numpy as np
import pytest

from depth.depth_folder import DepthFolder
from depth.depth_report import cross_reproject, depth_precision_table, grid_points, project_to_grid
from depth.recording_depth_step import RecordingDepthStep
from depth.recording_timeline import DepthJobSettings
from pose_calibration.estimation_step import GroupEstimation
from shared.camera_rig import CameraRigEntry, DepthReference
from shared.external_tool_runner import ExternalToolRunner
from shared.geometry import unproject_erp
from shared.image_preparation import ImagePreparationRecord
from synthetic_recording import SyntheticRecordingPlan, numbered_image, settings, write_synthetic_recording
from test_depth_inference import FAKE_DAP, FAKE_VDA, Progress, fake
from test_depth_selection import make_rig

ROOM_MIN, ROOM_MAX = np.array([-4.0, -1.5, -6.0]), np.array([4.0, 1.5, 6.0])     # box room, world metres


def record(size):
    return ImagePreparationRecord("c", size, None, (0, 0, *size), size, 1.0, 1.0, False, [])


def entry(projection, pose, size, intrinsics=None):
    return CameraRigEntry("c", "c", projection, "", size, size, intrinsics,
                          (90.0, -90.0) if projection != "perspective" else None, pose,
                          DepthReference(None, "g", 0, "radial", record(size), 1.0, 0, 0), None, None)


def pose(position, yaw_deg=0.0):
    a = np.radians(yaw_deg)
    out = np.eye(4)
    out[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    out[:3, 3] = position
    return out


def room_depth(camera, size):
    """Exact depth of the box room seen by a camera (radial ERP / planar perspective)."""
    width, height = size
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    uv = np.stack([u.ravel(), v.ravel()], 1)
    if camera.projection == "perspective":
        i = camera.intrinsics
        rays = np.stack([(uv[:, 0] - i["cx"]) / i["fx"], (uv[:, 1] - i["cy"]) / i["fy"], np.ones(len(uv))], 1)
    else:
        rays = unproject_erp(uv, width, height)
    world = rays @ camera.camera_to_world[:3, :3].T
    centre = camera.camera_to_world[:3, 3]
    with np.errstate(divide="ignore"):
        steps = np.where(world > 0, (ROOM_MAX - centre) / world, (ROOM_MIN - centre) / world)
    return np.min(np.where(np.isfinite(steps) & (steps > 0), steps, np.inf), axis=1).reshape(height, width)


def test_u20_precision_table():
    assert depth_precision_table(1.0) == {"1 m": 1.0, "3 m": 8.8, "5 m": 24.4, "10 m": 97.8, "15 m": 219.9}
    assert depth_precision_table(0.5)["10 m"] == pytest.approx(195.5, abs=0.1)


def test_grid_to_world_and_back_round_trip():
    for camera, size in ((entry("equirect", pose([1, 0.2, -2], 30), (256, 128)), (256, 128)),
                         (entry("perspective", pose([-1, 0, 1], -20), (160, 90), {"fx": 80, "fy": 80, "cx": 80,
                                                                                   "cy": 45}), (160, 90))):
        depth = room_depth(camera, size)
        world = grid_points(camera, record(size), depth, np.ones_like(depth, bool), stride=7)
        grid, expected = project_to_grid(camera, record(size), world)
        rows, columns = np.nonzero(np.ones_like(depth, bool)[::7, ::7])
        error = float(np.abs(grid - np.stack([columns * 7 + 0.5, rows * 7 + 0.5], 1)).max())
        assert error < 1e-6, f"{camera.projection} pixel error {error}"
        assert np.allclose(expected, depth[::7, ::7].ravel())


def test_u21_cross_reprojection_agrees_with_the_true_rig_and_not_with_a_turned_camera():
    size = (512, 256)
    a = entry("equirect", pose([0, 0, 0]), size)
    b = entry("equirect", pose([1.5, 0.3, 2.0], 40), size)
    depth_a, depth_b = room_depth(a, size), room_depth(b, size)
    ones = np.ones_like(depth_a, bool)
    true = cross_reproject(a, record(size), depth_a, ones, b, record(size), depth_b, ones)
    assert abs(true["ratio"] - 1) < 0.002 and true["median_error"] < 0.001, true
    tilt = np.radians(1.0)                                                          # rig says 1° tilted
    tilted = entry("equirect", b.camera_to_world @ np.array([[1, 0, 0, 0], [0, np.cos(tilt), -np.sin(tilt), 0],
                                                             [0, np.sin(tilt), np.cos(tilt), 0], [0, 0, 0, 1]]), size)
    wrong = cross_reproject(a, record(size), depth_a, ones, tilted, record(size), depth_b, ones)
    assert wrong["median_error"] > 0.02, wrong
    # a 1° turn about the vertical barely shows: floor and ceiling distances don't change (4.3 catches turns)
    long = cross_reproject(a, record(size), depth_a, ones, b, record(size), depth_b * 1.1, ones)
    assert long["ratio"] == pytest.approx(1.1, abs=0.01)                             # B reads 10 % long


def test_u18_u19_whole_block_with_fake_models(tmp_path, monkeypatch):
    dap, _ = fake(tmp_path, monkeypatch, "dap", FAKE_DAP, mode="number = lambda path: 1")    # raw 2.0 m everywhere
    vda, _ = fake(tmp_path, monkeypatch, "vda", FAKE_VDA)
    camera_settings = settings()
    plan = SyntheticRecordingPlan(seconds=0.5, camera_rates={"insta_1": 30.0, "insta_2": 30.0, "ottica_1": 30.0})
    recording = write_synthetic_recording(tmp_path / "rec", plan)
    session = tmp_path / "session"
    rig, rig_path = make_rig(session, camera_settings)
    for camera_id in ("insta_1", "insta_2", "ottica_1"):                            # calibration stills
        (session / "frames").mkdir(parents=True, exist_ok=True)
        import cv2
        size = camera_settings[camera_id].resolution
        cv2.imencode(".png", numbered_image(camera_id, 0, size)[::-1, ::-1])[1].tofile(
            str(session / "frames" / f"{camera_id}.png"))                            # as stored: flipped
    GroupEstimation("group", ["insta_1"], ["equirect"], np.eye(4)[None], np.full((1, 32, 64), 1.6, np.float32),
                    np.ones((1, 32, 64), bool), np.zeros((1, 32, 64, 3), np.uint8), None,
                    [record((64, 32))], [(90.0, -90.0)]).save(session / "estimate")
    job = DepthJobSettings(0.0, 0.5, ["insta_1", "insta_2", "ottica_1"])
    step = RecordingDepthStep(recording, rig, rig_path, DepthFolder(recording.path), camera_settings,
                              {"insta_1": dap, "insta_2": dap, "ottica_1": vda}, ExternalToolRunner(), job)
    summary = step.run_all(Progress())

    assert summary["cameras_done"] == ["insta_1", "insta_2"], summary["cameras_failed"]
    assert "radial" in summary["cameras_failed"]["ottica_1"]           # kind mismatch: a warning, not a stop
    folder = step.depth_folder
    depth, valid = folder.open_final("insta_1")
    ticks = step.timeline.tick_count
    assert (depth.dtype, depth.shape, valid.shape) == (np.float16, (ticks, 512, 1024), (ticks, 512, 1024))
    assert float(np.median(np.asarray(depth[valid], np.float32))) == pytest.approx(1.6, rel=0.01)
    del depth, valid
    assert folder.raw_input_hash("insta_1") is None and not (folder.raw_folder() / "insta_1.npy").exists()
    fits = folder.load_fits()
    for key in ("k", "flatness", "static_fraction", "k_by_distance", "stabilisation", "record", "model",
                "depth_kind", "precision_10bit_mm", "report_near_m", "scale_vs_other_cameras", "ticks", "grid"):
        assert key in fits["insta_1"], key
    assert fits["insta_1"]["k"] == pytest.approx(0.8, rel=0.01)
    assert "insta_1>insta_2" in fits["_cross_camera"] and fits["_summary"]["seconds"]["total"] > 0
    assert len(list(folder.previews_folder().glob("insta_1_tick*.png"))) == 3
