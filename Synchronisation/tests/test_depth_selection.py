"""Block 4, 3.1: recording selection/validation (4.1) and the timeline (4.2), on synthetic recordings
written by the real recorder (tests/synthetic_recording.py). Test plan: docs/test_plan_phase3_4.md U1–U4, U6."""
import json

import numpy as np
import pytest

from depth.depth_folder import DepthFolder
from depth.depth_job import default_job, estimate_disk_and_time
from depth.recording_depth_step import RecordingDepthStep
from depth.recording_timeline import DepthJobSettings, RecordingTimeline
from recording_files.recording_folder import RecordingFolder
from shared.camera_rig import CameraChoice, CameraRig, CameraRigEntry, DepthReference, RigCameraChoices
from shared.image_preparation import ImagePreparationRecord
from synthetic_recording import (CONFIG, START_NTP, SyntheticRecordingPlan, frame_number_in, settings,
                                 write_synthetic_recording)


def make_rig(folder, camera_settings, cameras=("insta_1", "insta_2", "ottica_1"), resolution_of=None):
    entries = []
    for camera_id in cameras:
        s = camera_settings[camera_id]
        size = (resolution_of or {}).get(camera_id, s.resolution)
        record = ImagePreparationRecord(camera_id, size, None, (0, 0, *size), size, 1.0, 1.0, False, [])
        entries.append(CameraRigEntry(
            camera_id=camera_id, name=s.name, projection=s.projection,
            preparation_fingerprint=s.preparation_fingerprint(), texture_resolution=size, source_resolution=size,
            intrinsics=None if s.projection == "equirect" else {"fx": 40.0, "fy": 40.0, "cx": 24.0, "cy": 14.0},
            lat_range_deg=(90.0, -90.0) if s.projection == "equirect" else None, camera_to_world=np.eye(4),
            depth_reference=DepthReference(folder / "estimate", "group", 0, "radial", record, 1.0, 0.5, 9.0),
            valid_mask_path=folder / "alignment" / f"{camera_id}.png",
            calibration_still_path=folder / "frames" / f"{camera_id}.png",
            preparation={"flip": s.flip, "stereo_eye": s.stereo_eye}))
    rig = CameraRig("session", -2.0, cameras[0], entries, {})
    path = folder / "alignment" / "rig.json"
    rig.save(path)
    return rig, path


def step_for(tmp_path, recording, camera_settings, rig, rig_path, job=None):
    return RecordingDepthStep(recording, rig, rig_path, DepthFolder(recording.path), camera_settings, None, None,
                              job or default_job(recording, rig, rig_path))


# ── U1 / U2: files, rig ↔ recording ──

def test_short_file_and_rig_mismatches_are_warnings_only(tmp_path):
    cameras = settings()
    recording = write_synthetic_recording(tmp_path / "rec", SyntheticRecordingPlan(seconds=0.5))
    video = recording.path / "ottica_1.yuv"
    video.write_bytes(video.read_bytes()[:-48 * 28 * 3 // 2])                 # one frame cut (stopped write)
    rig, rig_path = make_rig(tmp_path / "session", cameras, cameras=("insta_1", "ottica_1"),
                             resolution_of={"ottica_1": (64, 36)})
    rig.cameras.append(make_rig(tmp_path / "other", {**cameras, "insta_3": cameras["insta_1"]},
                                cameras=("insta_3",))[0].cameras[0])
    rig.cameras[-1].camera_id = "insta_3"
    issues = step_for(tmp_path, recording, cameras, rig, rig_path).validate()
    text = {(i.camera_id, i.message, i.excludes_camera) for i in issues}
    assert any(c == "ottica_1" and "14 frames" in m and "manifest says 15" in m for c, m, _ in text)
    assert ("insta_2", "recorded but not in the rig (not calibrated): excluded", True) in text
    assert any(c == "insta_3" and "not in this recording" in m for c, m, _ in text)
    assert any(c == "ottica_1" and "recorded at 48x28, calibrated at 64x36" in m for c, m, _ in text)


# ── U3: what changed since the recording / the calibration ──

def test_recorded_pixel_and_preparation_differences_get_different_messages(tmp_path):
    recorded_with = settings()
    recording = write_synthetic_recording(tmp_path / "rec", SyntheticRecordingPlan(seconds=0.2), recorded_with)
    now = json.loads(json.dumps(CONFIG))
    now["cameras"][0]["flip"] = False                                      # insta_1: recorded pixels differ
    now["models"][0]["timestamp_box"] = [0, 20, 10, 8]                     # ottica: preparation only
    now["cameras"][1]["model"] = "Insta 360 Pro2"
    now["models"].append({"name": "Low Ottica", "bandwidth": "lowest", "projection": "perspective",
                          "resolution": [48, 28]})
    now["cameras"][2]["model"] = "Low Ottica"                               # NDI bandwidth: recorded pixels
    messages = {i.camera_id: i.message for i in recording.find_issues(settings(now))}
    assert "recorded with flip True, the config now says False" in messages["insta_1"]
    assert "ndi_bandwidth recorded highest, now lowest" in messages["ottica_1"]
    assert "insta_2" not in messages

    now["cameras"][2]["model"] = "Ottica 4K"
    messages = {i.camera_id: i.message for i in recording.find_issues(settings(now))}
    assert "preparation settings changed since the recording" in messages["ottica_1"]
    assert "current ones are used" in messages["ottica_1"]

    rig, rig_path = make_rig(tmp_path / "session", recorded_with)
    issues = step_for(tmp_path, recording, settings(now), rig, rig_path).validate()
    since_calibration = [i.camera_id for i in issues if "changed since the calibration" in i.message]
    assert sorted(since_calibration) == ["insta_1", "ottica_1"]


# OLD-RECORDING COMPAT (record_20261210_172123): remove after the lab check (docs/test_plan_phase3_4.md §5).
def test_old_recording_with_another_flip_is_turned_when_read(tmp_path):
    recorded_with = json.loads(json.dumps(CONFIG))
    recorded_with["cameras"][0]["flip"] = False
    recording = write_synthetic_recording(tmp_path / "rec", SyntheticRecordingPlan(seconds=0.2), settings(recorded_with))
    raw = recording.open_video("insta_1").read_bgr(0)
    turned = recording.read_bgr_as_configured("insta_1", 0, settings()["insta_1"])
    assert np.array_equal(turned, raw[::-1, ::-1])
    assert np.array_equal(recording.read_bgr_as_configured("ottica_1", 0, settings()["ottica_1"]),
                          recording.open_video("ottica_1").read_bgr(0))


# ── U4: timeline ──

def test_timeline_takes_the_slowest_rate_and_marks_repeats(tmp_path):
    plan = SyntheticRecordingPlan(seconds=2.0, camera_rates={"insta_1": 30.0, "insta_2": 24.0, "ottica_1": 30.0},
                                  missing={"ottica_1": [10, 11]}, residual_ms={"insta_2": 30.0},
                                  dropped_at_rows={20: 3}, aligner_off_rows=[40])
    recording = write_synthetic_recording(tmp_path / "rec", plan)
    job = DepthJobSettings(0.0, 2.0, ["insta_1", "insta_2", "ottica_1"])
    t = RecordingTimeline.build_from(recording.read_snapshot_log(), job)

    assert t.fps == 24 and t.camera_rates["insta_2"] == pytest.approx(24.0, rel=0.03)
    assert t.tick_count == 48 and np.all(np.abs(t.tick_times - START_NTP - np.arange(48) / 24) <= 1 / 60 + 1e-6)   # nearest row
    # each tick reads the frame the camera had at that time
    for camera_id in job.camera_ids:
        video = recording.open_video(camera_id)
        for tick in range(t.tick_count):
            number = frame_number_in(video.read_bgr(int(t.frame_index[camera_id][tick])))
            expected = int(np.floor(t.rows[tick] / plan.snapshot_rate * plan.camera_rates[camera_id] + 1e-9)) % 28
            if camera_id == "ottica_1" and t.rows[tick] in (10, 11):
                expected = 9                                                  # missing rows repeat frame 9
            assert number == expected, (camera_id, tick)
        # a repeat is exactly "same image as the previous tick"
        numbers = [t.frame_index[camera_id][k] for k in range(t.tick_count)]
        assert list(t.is_repeat[camera_id]) == [False] + [numbers[k] == numbers[k - 1] for k in range(1, len(numbers))]
    assert t.report["repeated_rows"]["ottica_1"] == {"missing": 2, "same_frame": 0}
    assert t.report["repeated_rows"]["insta_2"]["same_frame"] == 12            # 60 rows, 48 different frames
    assert t.report["dropped_snapshots"] == 3 and t.report["aligner_off_rows"] == 1
    assert t.report["sync_flagged_ticks"] == t.tick_count                      # 30 ms > half a tick (20.8 ms)
    assert any("alignment OFF" in w for w in t.warnings)

    t.save(tmp_path / "timeline.json")
    back = RecordingTimeline.load(tmp_path / "timeline.json")
    assert back.fps == t.fps and np.array_equal(back.frame_index["insta_2"], t.frame_index["insta_2"])
    assert np.array_equal(back.is_repeat["ottica_1"], t.is_repeat["ottica_1"]) and back.report == t.report


def test_timeline_clip_window_and_a_slow_camera(tmp_path):
    plan = SyntheticRecordingPlan(seconds=3.0, camera_rates={"insta_1": 30.0, "insta_2": 2.5, "ottica_1": 30.0})
    recording = write_synthetic_recording(tmp_path / "rec", plan)
    t = RecordingTimeline.build_from(recording.read_snapshot_log(), DepthJobSettings(1.0, 2.0, ["insta_1", "insta_2"]))
    assert t.fps == 2 and t.tick_count == 3
    assert np.allclose(t.tick_times - START_NTP, [1.0, 1.5, 2.0], atol=1 / 60)
    assert t.report["frames_to_infer"] == {"insta_1": 3, "insta_2": 3}
    with pytest.raises(ValueError, match="no snapshot"):
        RecordingTimeline.build_from(recording.read_snapshot_log(), DepthJobSettings(5.0, 6.0, ["insta_1"]))


# ── depth folder, default job, estimate ──

def test_depth_folder_rig_copy_timeline_and_archive(tmp_path):
    cameras = settings()
    recording = write_synthetic_recording(tmp_path / "rec", SyntheticRecordingPlan(seconds=1.0))
    rig, rig_path = make_rig(tmp_path / "session", cameras)
    RigCameraChoices({"ottica_1": CameraChoice(False, "test", "2026-12-11", "user")}).save(rig_path)
    job = default_job(recording, rig, rig_path)
    assert job.camera_ids == ["insta_1", "insta_2"] and job.clip_end_s == pytest.approx(29 / 30)

    step = step_for(tmp_path, recording, cameras, rig, rig_path, job)
    folder = step.depth_folder
    assert folder.completed_steps() == []
    timeline = step.build_timeline()
    assert folder.completed_steps() == ["timeline"] and folder.load_timeline().fps == timeline.fps == 30
    copy = folder.load_rig()
    assert copy.entry("insta_1").calibration_still_path == rig.entry("insta_1").calibration_still_path
    assert copy.entry("insta_1").depth_reference.estimation_folder.is_absolute()
    assert not RigCameraChoices.load(folder.rig_copy_path()).is_included("ottica_1")

    (folder.path / "insta_1.npy").write_bytes(b"later output")
    (folder.path / "depth_fit.json").write_text("{}", encoding="utf-8")
    assert folder.completed_steps() == ["timeline", "depth"]
    folder.archive_outputs_after("timeline")
    assert folder.completed_steps() == ["timeline"] and not (folder.path / "insta_1.npy").exists()
    assert len(list((folder.path / "_discarded").glob("*/insta_1.npy"))) == 1
    assert DepthFolder.open(folder.path).path == folder.path == DepthFolder.open(recording.path).path

    estimate = estimate_disk_and_time(recording, rig, job, {"dap": 0.1, "video_depth_anything": 0.2}, timeline)
    frames = timeline.report["frames_to_infer"]["insta_1"]
    assert estimate.per_camera["insta_1"] == (1024 * 512 * (2 * frames + 3 * timeline.tick_count), frames * 0.1 + 15.0)
