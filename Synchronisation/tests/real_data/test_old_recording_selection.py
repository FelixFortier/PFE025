"""TEMPORARY (docs/test_plan_phase3_4.md R1–R3): the 17:21 recording with the 23:07 rig."""
import json

import pytest

from depth.depth_folder import DepthFolder
from depth.depth_job import default_job, estimate_disk_and_time
from depth.recording_depth_step import RecordingDepthStep
from recording_files.recording_folder import RecordingFolder
from shared.camera_rig import CameraRig
from shared.camera_settings import load_camera_settings

CONFIG_PATH = __import__("pathlib").Path(__file__).resolve().parents[2] / "config.json"


@pytest.fixture(scope="module")
def step(real_paths, tmp_path_factory):
    recording = RecordingFolder(real_paths["recording"])
    rig_path = real_paths["session"] / "alignment" / "rig.json"
    rig = CameraRig.load(rig_path)
    settings = load_camera_settings(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    folder = DepthFolder(tmp_path_factory.mktemp("rec"))           # outputs NOT in the real recording
    return RecordingDepthStep(recording, rig, rig_path, folder, settings, None, None,
                              default_job(recording, rig, rig_path))


def test_r1_issues_are_the_expected_ones(step):
    issues = step.validate()
    by_camera = {}
    for issue in issues:
        by_camera.setdefault(issue.camera_id, []).append(issue.message)
    for insta in ("insta360_pro2_1", "insta360_pro2_2", "insta360_pro2_3"):
        assert any("flip False, the config now says True" in m for m in by_camera[insta]), by_camera[insta]
    for ottica in ("ottica_4k_1", "ottica_4k_2"):
        assert any("preparation settings changed" in m for m in by_camera[ottica]), by_camera[ottica]
    assert any("28 snapshots dropped" in m for m in by_camera[None])
    assert not any(i.excludes_camera for i in issues)
    assert not any("since the calibration" in i.message for i in issues)   # current settings = the rig's


def test_r2_r3_rig_copy_and_timeline(step):
    timeline = step.build_timeline()
    assert step.depth_folder.load_rig().entry("ottica_4k_2").intrinsics["fx"] == pytest.approx(806, abs=2)
    assert timeline.fps == 2 and timeline.report["snapshots"] == 35
    assert timeline.report["sync_max_ms"] <= 199.3 and timeline.report["sync_flagged_ticks"] == 0
    estimate = estimate_disk_and_time(step.recording, step.rig, step.job, timeline=timeline)
    print("timeline", timeline.report, "estimate", estimate)
