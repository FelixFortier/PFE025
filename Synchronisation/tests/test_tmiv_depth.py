"""Phase 4.3: depth upsampling to texture size and the TMIV depth video."""
import numpy as np
import pytest

from shared.image_preparation import ImagePreparationRecord
from tmiv.tmiv_depth import DepthUpsampler, write_depth_video


def record(source, output, crop=None, eye_rows=None):
    crop = crop or (0, 0, *source)
    return ImagePreparationRecord("c", source, eye_rows, crop, output, (crop[2] - crop[0]) / output[0],
                                  (crop[3] - crop[1]) / output[1], False, [])


def test_same_size_is_exact_and_a_plane_upsamples_exactly_in_inverse_depth():
    depth = np.random.default_rng(0).uniform(1, 5, (8, 16)).astype(np.float32)
    same, ok = DepthUpsampler.build(record((16, 8), (16, 8)), (16, 8))(depth, np.ones_like(depth, bool))
    assert np.allclose(same, depth, rtol=1e-6) and ok.all()
    x = np.arange(16) + 0.5
    plane = np.tile(1 / (0.2 + 0.01 * x), (8, 1)).astype(np.float32)          # 1/depth linear across the grid
    up, ok = DepthUpsampler.build(record((64, 32), (16, 8)), (64, 32))(plane, np.ones_like(plane, bool))
    truth = 1 / (0.2 + 0.01 * (np.arange(64) + 0.5) / 4)
    error = float(np.abs(up[:, 4:-4] / truth[4:-4] - 1).max())
    assert error < 1e-5, f"plane error {error:.1e}"


def test_depth_edges_stay_sharp_and_invalid_stays_invalid():
    depth = np.full((8, 16), 2.0, np.float32)
    depth[:, 8:] = 6.0
    valid = np.ones_like(depth, bool)
    valid[0, 0] = False
    up, ok = DepthUpsampler.build(record((64, 32), (16, 8)), (64, 32))(depth, valid)
    assert np.all(np.isclose(up[ok], 2.0, rtol=1e-6) | np.isclose(up[ok], 6.0, rtol=1e-6))   # nothing in between
    assert not ok[0, 0] and not ok[0, 3] and ok[0, 6]                         # nearest grid pixel (0, 0) is invalid


def test_panorama_seam_wraps_and_crops_and_eyes_map_back():
    depth = np.full((8, 16), 3.0, np.float32)
    depth[:, -1] = 3.3
    seam = DepthUpsampler.build(record((32, 16), (16, 8)), (32, 16), wraps=True)
    up, ok = seam(depth, np.ones_like(depth, bool))
    assert 3.0 < up[5, 0] < 3.3 and ok[5, 0]                                  # left edge blends with the last column
    flat, _ = DepthUpsampler.build(record((32, 16), (16, 8)), (32, 16))(depth, np.ones_like(depth, bool))
    assert flat[5, 0] == 3.0                                                  # without wrap: clamped
    cropped = DepthUpsampler.build(record((16, 8), (12, 8), crop=(2, 0, 14, 8)), (16, 8))
    _, ok = cropped(np.ones((8, 12), np.float32), np.ones((8, 12), bool))
    assert not ok[:, :2].any() and ok[:, 2:14].all() and not ok[:, 14:].any()  # outside the model crop: invalid
    eye = record((16, 16), (16, 8), crop=(0, 8, 16, 16), eye_rows=(8, 16))     # bottom eye
    values = np.arange(8 * 16, dtype=np.float32).reshape(8, 16) + 1
    up, _ = DepthUpsampler.build(eye, (16, 8), eye_top_row=8)(values, np.ones((8, 16), bool))
    assert np.allclose(up, values, rtol=1e-6)


def test_depth_video_levels_and_chroma(tmp_path):
    depth = np.stack([np.full((4, 8), 2.0, np.float32), np.full((4, 8), 0.5, np.float32)])
    valid = np.ones_like(depth, bool)
    valid[1, 0, 0] = False
    record_ = write_depth_video(depth, valid, DepthUpsampler.build(record((8, 4), (8, 4)), (8, 4)), 1.0,
                                tmp_path / "d.yuv")
    data = np.fromfile(str(tmp_path / "d.yuv"), "<u2").reshape(2, -1)
    assert data.shape == (2, 8 * 4 * 3 // 2)
    assert np.all(data[0, :32] == 32768) and np.all(data[0, 32:] == 32768)    # 65535·1/2 rounds to 32768
    assert data[1, 0] == 0 and np.all(data[1, 1:32] == 65535)                 # invalid, closer than near clipped
    assert record_["closer_than_near"] == pytest.approx(31 / 64) and record_["invalid"] == pytest.approx(1 / 64)


def test_half_and_quarter_scale_keep_geometry():
    from tmiv.tmiv_conventions import build_tmiv_camera, scaled_size
    from tmiv.tmiv_textures import texture_frame
    import types
    assert scaled_size((3840, 1920), 0.5) == (1920, 960) and scaled_size((1280, 720), 0.25) == (320, 180)
    with pytest.raises(ValueError, match="scale 0.3"):
        scaled_size((64, 32), 0.3)
    # a perspective camera at half size: a world point lands on the same scaled pixel
    entry = types.SimpleNamespace(camera_id="cam", camera_to_world=np.eye(4),
                                  texture_resolution=(1280, 720), projection="perspective",
                                  intrinsics={"fx": 900.0, "fy": 905.0, "cx": 639.0, "cy": 361.0})
    camera, _ = build_tmiv_camera(entry, 1.0, 0.5)
    point = np.array([0.3, -0.2, 2.0])                                     # OpenCV camera coordinates
    full = (900 * point[0] / point[2] + 639, 905 * point[1] / point[2] + 361)
    half = (camera["Focal"][0] * point[0] / point[2] + camera["Principle_point"][0],
            camera["Focal"][1] * point[1] / point[2] + camera["Principle_point"][1])
    assert camera["Resolution"] == [640, 360]
    assert max(abs((full[0] + 0.5) / 2 - 0.5 - half[0]), abs((full[1] + 0.5) / 2 - 0.5 - half[1])) < 1e-9
    # texture: area average; depth: output pixel reads the texture position (i + 0.5) / scale
    y = np.arange(64 * 32, dtype=np.uint8).reshape(32, 64)
    planes = (y, np.full((16, 32), 100, np.uint8), np.full((16, 32), 50, np.uint8))
    ys, us, vs = texture_frame(planes, False, None, None, None, 0.25)
    assert ys.shape == (8, 16) and us.shape == (4, 8) and abs(float(ys[0, 0]) - y[:4, :4].mean()) <= 0.5
    depth = np.tile(np.arange(100, 164, dtype=np.float32), (32, 1))   # gentle slope: blended
    out, ok = DepthUpsampler.build(record((64, 32), (64, 32)), (16, 8), scale=0.25)(depth, np.ones_like(depth, bool))
    assert ok.all() and abs(float(out[0, 0]) - 101.5) < 0.01 and abs(float(out[0, 15]) - 161.5) < 0.01
