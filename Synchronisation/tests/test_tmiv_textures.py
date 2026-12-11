"""Phase 4.2: TMIV texture videos (frames per tick, old-recording turn, Ottica undistortion, eye crop)."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from intrinsics.intrinsics_profile import load_lens_profile
from recording_files.recording_folder import RawI420Video
from shared.camera_settings import load_camera_settings
from shared.image_preparation import FULL_RESOLUTION, CameraImagePreparer
from tmiv.tmiv_textures import chroma_maps, texture_frame, write_texture_video

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text(encoding="utf-8"))


def raw_video(path, width, height, count):
    """Frame k: Y = 10k + column ramp, U = k, V = 200 − k."""
    frames = []
    for k in range(count):
        y = (10 * k + np.arange(width)[None, :] % 7 + np.zeros((height, 1))).astype(np.uint8)
        frames += [y.ravel(), np.full(width * height // 4, k, np.uint8), np.full(width * height // 4, 200 - k, np.uint8)]
    np.concatenate(frames).tofile(str(path))
    return RawI420Video(path, width, height)


def read_frames(path, width, height):
    data = np.fromfile(str(path), np.uint8).reshape(-1, width * height * 3 // 2)
    return [(f[:width * height].reshape(height, width), f[width * height:width * height * 5 // 4]) for f in data]


def test_one_frame_per_tick_turned_and_size_checked(tmp_path):
    video = raw_video(tmp_path / "cam.yuv", 16, 8, 6)
    record = write_texture_video(video, np.array([0, 0, 2, 5]), tmp_path / "out" / "t.yuv", False, None, None, (16, 8))
    frames = read_frames(tmp_path / "out" / "t.yuv", 16, 8)
    assert [int(u[0]) for _, u in frames] == [0, 0, 2, 5] and record["frames"] == 4
    write_texture_video(video, np.array([3]), tmp_path / "turned.yuv", True, None, None, (16, 8))
    (y, _), = read_frames(tmp_path / "turned.yuv", 16, 8)
    assert np.array_equal(y, video.read_planes(3)[0][::-1, ::-1])
    with pytest.raises(ValueError, match="rig says"):
        write_texture_video(video, np.array([0]), tmp_path / "bad.yuv", False, None, None, (8, 8))
    assert not (tmp_path / "bad.yuv").exists()


def test_eye_crop_keeps_chroma_aligned():
    y = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)
    u = np.arange(64, dtype=np.uint8).reshape(8, 8)
    out_y, out_u, out_v = texture_frame((y, u, u.copy()), False, None, None, (8, 16))
    assert np.array_equal(out_y, y[8:]) and np.array_equal(out_u, u[4:]) and out_v.shape == (4, 8)
    with pytest.raises(ValueError, match="even"):
        texture_frame((y, u, u), False, None, None, (7, 15))


def test_chroma_maps_follow_the_luma_maps():
    h, w = 32, 64
    map_x, map_y = np.meshgrid(np.arange(w, dtype=np.float32) + 4, np.arange(h, dtype=np.float32) - 2)
    cx, cy = chroma_maps(map_x, map_y)                       # a 4 px / −2 px luma shift = 2 / −1 chroma
    assert np.allclose(cx[3:-3, 3:-3] - np.arange(w // 2)[None, 3:-3], 2)
    assert np.allclose(cy[3:-3, 3:-3] - np.arange(h // 2)[3:-3, None], -1)


def test_ottica_texture_matches_the_depth_preparation_with_the_real_lens_profile():
    settings = load_camera_settings(CONFIG)["ottica_4k_1"]
    preparer = CameraImagePreparer(settings, None, load_lens_profile(settings))
    rng = np.random.default_rng(0)
    bgr = cv2.resize(rng.integers(0, 255, (45, 80, 3), dtype=np.uint8), (1280, 720), interpolation=cv2.INTER_CUBIC)
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    planes = (i420[:720], i420[720:900].reshape(360, 640), i420[900:].reshape(360, 640))
    maps = preparer.undistortion_maps(1280, 720)
    assert maps is not None, "no lens profile for ottica_4k_1"
    y, u, _ = texture_frame(planes, False, maps, chroma_maps(*maps), None)
    prepared = preparer.prepare(bgr, FULL_RESOLUTION)
    expected = cv2.cvtColor(prepared.image_bgr, cv2.COLOR_BGR2YUV_I420)
    inside = prepared.valid_mask[8:-8, 8:-8]
    luma_error = np.abs(y.astype(int) - expected[:720].astype(int))[8:-8, 8:-8][inside]
    chroma_error = np.abs(u.astype(int) - expected[720:900].reshape(360, 640).astype(int))[4:-4, 4:-4]
    assert np.percentile(luma_error, 99) <= 3, f"luma p99 {np.percentile(luma_error, 99)}"
    assert np.percentile(chroma_error, 99) <= 4, f"chroma p99 {np.percentile(chroma_error, 99)}"
    assert np.abs(maps[0] - np.arange(1280)[None, :]).max() > 1    # the profile really moves pixels
