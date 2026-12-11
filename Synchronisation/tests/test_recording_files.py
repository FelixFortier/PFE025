"""RecordingFileWriter + RecordingFolder with synthetic snapshots (no camera needed)."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from gst_camera_stream import TimestampedFrame
from recording_files.recording_file_writer import RecordingFileWriter, RecordingRefusedError
from recording_files.recording_folder import RecordingFolder
from shared.camera_settings import load_camera_settings
from stream_aligner import AlignedSnapshot

CONFIG = {
    "models": [
        {"name": "Ottica 4K", "bandwidth": "highest", "projection": "perspective", "resolution": [64, 36]},
        {"name": "Insta 360 Pro2", "bandwidth": "", "projection": "equirect", "resolution": [96, 48]},
    ],
    "cameras": [
        {"id": "ottica", "name": "Ottica", "model": "Ottica 4K", "protocol": "ndi", "flip": False},
        {"id": "insta", "name": "Insta", "model": "Insta 360 Pro2", "protocol": "rtsp", "flip": False,
         "lat_top_deg": 90, "lat_bottom_deg": -90},
    ],
}
SETTINGS = load_camera_settings(CONFIG)
SIZES = {"ottica": (64, 36), "insta": (96, 48)}


def image(camera_id: str, value: int, size=None) -> np.ndarray:
    width, height = size or SIZES[camera_id]
    rng = np.random.default_rng(value)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def frame(camera_id, value, ntp, size=None):
    return TimestampedFrame(frame=image(camera_id, value, size), ntp_timestamp=ntp, capture_monotonic=0.0)


def snapshot(reference_ntp, **frames):
    return AlignedSnapshot(reference_ntp=reference_ntp, frames=frames,
                           residuals_ms={cid: 1.5 for cid, f in frames.items() if f is not None})


def new_writer(folder: Path) -> RecordingFileWriter:
    return RecordingFileWriter(folder, [SETTINGS["ottica"], SETTINGS["insta"]], time_reference_camera_id="ottica")


def test_waits_for_every_camera_then_writes_one_row_per_snapshot(tmp_path: Path):
    writer = new_writer(tmp_path)
    assert writer.write_snapshot(snapshot(1.0, ottica=frame("ottica", 1, 1.0), insta=None), True, 0) is False
    assert not (tmp_path / "ottica.yuv").exists()                                       # R1
    assert writer.waiting_for == ["insta"]

    assert writer.write_snapshot(snapshot(2.0, ottica=frame("ottica", 2, 2.0), insta=frame("insta", 2, 2.0)), True, 0)
    writer.write_snapshot(snapshot(3.0, ottica=frame("ottica", 3, 3.0), insta=None), True, 0)        # insta missing
    writer.write_snapshot(snapshot(4.0, ottica=frame("ottica", 4, 4.0), insta=frame("insta", 2, 2.0)), True, 2)
    writer.write_snapshot(snapshot(5.0, ottica=frame("ottica", 5, 5.0), insta=frame("insta", 5, 5.0)), True, 3)
    manifest = writer.close(dropped_total=3)

    assert manifest.snapshot_count == 4
    assert manifest.dropped_total == 3
    assert manifest.time_reference_camera_id == "ottica"
    assert all(info.frame_count == 4 for info in manifest.cameras.values())             # row k = snapshot k

    recording = RecordingFolder(tmp_path)
    insta_log = recording.read_camera_log("insta")
    assert [r.repeated_missing for r in insta_log] == [False, True, False, False]
    assert [r.repeated_same_frame for r in insta_log] == [False, False, True, False]   # same ntp 2.0 again
    assert [r.ntp_timestamp for r in insta_log] == [2.0, 2.0, 2.0, 5.0]
    assert not any(r.repeated for r in recording.read_camera_log("ottica"))

    rows = recording.read_snapshot_log()
    assert [r.dropped_before for r in rows] == [0, 0, 2, 1]
    assert rows[1].repeated_missing["insta"] and "insta" not in rows[1].residual_ms
    assert rows[2].repeated_same_frame["insta"]

    video = recording.open_video("insta")
    assert video.frame_count == 4 and video.extra_bytes == 0
    # a repeated frame is a byte copy of the previous one
    assert all(np.array_equal(a, b) for a, b in zip(video.read_planes(0), video.read_planes(1)))
    # the stored frame is the I420 conversion of what the camera sent
    expected_i420 = cv2.cvtColor(image("insta", 5), cv2.COLOR_BGR2YUV_I420)
    assert np.array_equal(video.read_planes(3)[0], expected_i420[:48])
    # BGR read back = OpenCV's own I420 → BGR of the same bytes (I420 averages colour over 2x2 pixels)
    assert np.array_equal(video.read_bgr(3), cv2.cvtColor(expected_i420, cv2.COLOR_YUV2BGR_I420))

    issues = recording.find_issues(SETTINGS)
    assert not any(i.excludes_camera for i in issues)
    assert [i.message for i in issues if i.camera_id == "insta"] == [
        "1 of 4 frames repeated because the camera had no frame (stream lag or dropout)"]


def test_odd_frame_size_refuses_to_start(tmp_path: Path):
    writer = new_writer(tmp_path)
    with pytest.raises(RecordingRefusedError, match="odd"):
        writer.write_snapshot(snapshot(1.0, ottica=frame("ottica", 1, 1.0, size=(63, 36)),
                                       insta=frame("insta", 1, 1.0)), True, 0)
    assert not (tmp_path / "ottica.yuv").exists() and not (tmp_path / "insta.yuv").exists()
    manifest = writer.close()
    assert manifest.snapshot_count == 0


def test_frame_size_change_stops_only_that_camera(tmp_path: Path):
    writer = new_writer(tmp_path)
    writer.write_snapshot(snapshot(1.0, ottica=frame("ottica", 1, 1.0), insta=frame("insta", 1, 1.0)), True, 0)
    writer.write_snapshot(snapshot(2.0, ottica=frame("ottica", 2, 2.0, size=(32, 18)), insta=frame("insta", 2, 2.0)), True, 0)
    writer.write_snapshot(snapshot(3.0, ottica=frame("ottica", 3, 3.0), insta=frame("insta", 3, 3.0)), True, 0)
    manifest = writer.close()

    assert manifest.cameras["ottica"].frame_count == 1
    assert manifest.cameras["insta"].frame_count == 3
    assert "frame size changed" in manifest.cameras["ottica"].flagged[0]

    recording = RecordingFolder(tmp_path)
    assert recording.open_video("ottica").frame_count == 1
    assert "ottica" not in recording.read_snapshot_log()[2].camera_ntp
    excluded = [i.camera_id for i in recording.find_issues(SETTINGS) if i.excludes_camera]
    assert excluded == ["ottica"]


def test_flags_resolution_mismatch_timestamp_going_back_and_aligner_off(tmp_path: Path):
    writer = new_writer(tmp_path)
    big = (128, 64)                                    # config expects 96x48
    writer.write_snapshot(snapshot(1.0, ottica=frame("ottica", 1, 5.0), insta=frame("insta", 1, 1.0, big)), False, 0)
    writer.write_snapshot(snapshot(2.0, ottica=frame("ottica", 2, 4.0), insta=frame("insta", 2, 2.0, big)), False, 0)
    manifest = writer.close()

    assert manifest.time_reference_camera_id is None   # alignment never on
    assert any("config expects 96x48" in f for f in manifest.cameras["insta"].flagged)
    assert any("timestamp went backwards 1 time" in f for f in manifest.cameras["ottica"].flagged)
    messages = [i.message for i in RecordingFolder(tmp_path).find_issues(SETTINGS)]
    assert any("alignment OFF" in m for m in messages)


def test_find_issues_reports_changed_settings_and_damaged_file(tmp_path: Path):
    writer = new_writer(tmp_path)
    writer.write_snapshot(snapshot(1.0, ottica=frame("ottica", 1, 1.0), insta=frame("insta", 1, 1.0)), True, 0)
    writer.close()
    with open(tmp_path / "insta.yuv", "ab") as handle:
        handle.write(b"\0" * 10)                       # e.g. a frame written twice / a cut write

    flipped = dict(CONFIG, cameras=[dict(CONFIG["cameras"][0], flip=True), CONFIG["cameras"][1]])
    issues = RecordingFolder(tmp_path).find_issues(load_camera_settings(flipped))
    assert any(i.camera_id == "ottica" and "flip False, the config now says True" in i.message for i in issues)
    assert any(i.camera_id == "insta" and "extra bytes" in i.message and i.excludes_camera for i in issues)


def test_legacy_folder_without_manifest_is_refused(tmp_path: Path):
    (tmp_path / "Insta_1.yuv").write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        RecordingFolder(tmp_path)


def test_read_only_frames_are_recorded_and_luma_matches_numpy(tmp_path: Path):
    """Separate-process streams hand over read-only frames, uncopied; mean_luma is computed with cv2.mean."""
    writer = new_writer(tmp_path)
    frames = {camera_id: frame(camera_id, 7, 1.0) for camera_id in SIZES}
    for timestamped in frames.values():
        timestamped.frame.flags.writeable = False
    assert writer.write_snapshot(snapshot(1.0, **frames), True, 0)
    writer.close(dropped_total=0)

    for camera_id, (width, height) in SIZES.items():
        expected_i420 = cv2.cvtColor(frames[camera_id].frame, cv2.COLOR_BGR2YUV_I420)
        assert (tmp_path / f"{camera_id}.yuv").read_bytes() == expected_i420.tobytes()
        logged_luma = float((tmp_path / f"{camera_id}.csv").read_text().splitlines()[1].split(",")[2])
        assert logged_luma == pytest.approx(float(expected_i420[:height].mean()), abs=0.005)
