"""CameraImagePreparer, geometry and the static mask files (step 3, 2026-12-10)."""
from pathlib import Path

import cv2
import numpy as np

from shared.camera_settings import CameraSettings, load_camera_settings
from shared.geometry import (model_intrinsics_to_full_resolution, opencv_camera_matrix_to_pixel_centre,
                             unproject_erp, unproject_perspective)
from shared.image_preparation import (FULL_RESOLUTION, CameraImagePreparer, PreparationTarget,
                                      black_band_mask, load_static_mask, read_colour_image, save_static_mask)
from shared.views import erp_pixels_to_rays

DAP_TARGET = PreparationTarget("model_input", (1024, 512), crop_to_aspect=False, stretch_eye_to_2_1=True,
                               resize_method="cubic")
VGGT_TARGET = PreparationTarget("model_input", (518, 294), crop_to_aspect=True, stretch_eye_to_2_1=False)


def _settings(projection="equirect", resolution=(3840, 1920), **changes):
    values = dict(camera_id="cam", name="Cam", model="M", protocol="rtsp", projection=projection,
                  resolution=resolution, flip=False, stereo_eye=None, lat_top_deg=90.0, lat_bottom_deg=-90.0,
                  ndi_bandwidth=None, lens_profile_path=None, static_mask_path=None, timestamp_box=None)
    values.update(changes)
    return CameraSettings(**values)


def _noise(width, height, seed=0):
    return np.random.default_rng(seed).integers(30, 255, (height, width, 3), dtype=np.uint8)


def test_round_trip_output_source_output_for_every_target():
    cases = [(_settings(), _noise(3840, 1920), DAP_TARGET),
             (_settings("perspective", (1280, 720), lat_top_deg=None, lat_bottom_deg=None), _noise(1280, 720), VGGT_TARGET),
             (_settings("equirect_stereo_tb", (3840, 3840), stereo_eye="bottom"), _noise(3840, 3840), DAP_TARGET),
             (_settings("equirect_stereo_tb", (3840, 3840), stereo_eye="top"), _noise(3840, 3840), FULL_RESOLUTION)]
    points = np.array([[0.5, 0.5], [17.25, 3.75], [200.5, 100.5], [400.0, 250.0]])
    for settings, frame, target in cases:
        record = CameraImagePreparer(settings).prepare(frame, target).record
        back = record.source_to_output_pixel(record.output_to_source_pixel(points))
        assert np.allclose(back, points), (settings.projection, target)


def test_suometry_bottom_eye_is_cropped_and_stretched_to_2_to_1():
    frame = np.zeros((3840, 3840, 3), np.uint8) + 50
    frame[1920:] = 200                                   # the bottom eye is brighter
    prepared = CameraImagePreparer(_settings("equirect_stereo_tb", (3840, 3840), stereo_eye="bottom")).prepare(frame, DAP_TARGET)
    record = prepared.record
    assert record.eye_rows == (1920, 3840) and record.crop_box == (0, 1920, 3840, 3840)
    assert prepared.image_bgr.shape == (512, 1024, 3) and prepared.image_bgr.min() == 200
    assert np.isclose(record.scale_x, 3.75) and np.isclose(record.scale_y, 1920 / 512)
    full = CameraImagePreparer(_settings("equirect_stereo_tb", (3840, 3840), stereo_eye="bottom")).prepare(frame, FULL_RESOLUTION)
    assert full.image_bgr.shape == (1920, 3840, 3)           # texture = one eye, W × H/2


def test_ottica_crop_for_vggt_and_intrinsics_back_to_full_resolution():
    prepared = CameraImagePreparer(_settings("perspective", (1280, 720))).prepare(_noise(1280, 720), VGGT_TARGET)
    record = prepared.record
    assert record.crop_box == (6, 0, 1274, 720) and prepared.image_bgr.shape == (294, 518, 3)
    K_model = opencv_camera_matrix_to_pixel_centre(np.array([[400.0, 0, 258.5], [0, 400.0, 146.5], [0, 0, 1]]))
    full = model_intrinsics_to_full_resolution(K_model, record)
    assert np.isclose(full["cx"], 640) and np.isclose(full["cy"], 360)
    assert np.isclose(full["fx"], 400 * 1268 / 518) and np.isclose(full["fy"], 400 * 720 / 294)


def test_masks_timestamp_box_static_mask_and_black_band():
    settings = _settings("perspective", (1280, 720), timestamp_box=(0, 668, 380, 52))
    static = np.ones((720, 1280), bool); static[:100, :100] = False
    prepared = CameraImagePreparer(settings, static_mask=static).prepare(_noise(1280, 720), FULL_RESOLUTION)
    assert not prepared.valid_mask[700, 10] and not prepared.valid_mask[50, 50]
    assert prepared.valid_mask[700, 400] and prepared.valid_mask[360, 640]

    panorama = _noise(3840, 1920)
    panorama[1289:] = 0                                  # black bottom band, like Insta_3
    panorama[1280:1289, :500] = 0                        # ragged border touching it
    panorama[100:300, 1000:2000] = 0                     # a black screen or ceiling patch: must stay valid
    panorama[0] = 0                                      # all-black zenith row (a band of one row) ...
    panorama[1:200, 2500:3000] = 0                       # ... touching a black ceiling: only its first rows are masked
    prepared = CameraImagePreparer(_settings()).prepare(panorama, FULL_RESOLUTION)
    assert not prepared.valid_mask[1500].any() and not prepared.valid_mask[1282, :500].any()
    assert prepared.valid_mask[200, 1500] and prepared.valid_mask[1282, 600]
    assert not prepared.valid_mask[0].any() and not prepared.valid_mask[5, 2600] and prepared.valid_mask[100, 2600]
    assert any("black band" in note for note in prepared.record.notes)
    assert not black_band_mask(_noise(64, 32)).any()


def test_size_mismatch_and_unusable_lens_profile_are_notes_not_errors():
    from intrinsics.intrinsics_profile import profile_from_field_of_view
    square_profile = profile_from_field_of_view("cam", (1000, 1000), 90.0)        # other aspect ratio: unusable
    prepared = CameraImagePreparer(_settings("perspective", (1280, 720)), lens_profile=square_profile).prepare(_noise(640, 360), FULL_RESOLUTION)
    assert len(prepared.record.notes) == 2 and prepared.image_bgr.shape == (360, 640, 3)
    assert not prepared.record.undistorted


def test_unproject_erp_matches_views_and_handles_partial_latitude():
    pixels = np.array([[1920.0, 960.0], [0.5, 0.5], [3000.25, 1700.75]])
    # views.erp_pixels_to_rays takes pixel indices (it adds 0.5 itself); unproject_erp takes centres
    assert np.allclose(unproject_erp(pixels, 3840, 1920), erp_pixels_to_rays(pixels - 0.5, 3840, 1920))
    assert np.allclose(unproject_erp([[1920.0, 960.0]], 3840, 1920), [[0, 0, 1]])
    centre_row = unproject_erp([[1920.0, 480.0]], 3840, 960, lat_range_deg=(60.0, -30.0))
    assert np.allclose(centre_row, [[0, -np.sin(np.radians(15)), np.cos(np.radians(15))]])
    assert np.allclose(unproject_perspective([[740.0, 360.0]], {"fx": 100, "fy": 100, "cx": 640, "cy": 360}), [[1, 0, 1]])


def test_static_mask_save_load_and_read_colour_image(tmp_path):
    settings = _settings(static_mask_path=tmp_path / "masks é" / "cam.png")
    mask = np.ones((20, 40), bool); mask[5:10, 5:10] = False
    path = save_static_mask(settings, mask)
    assert np.array_equal(load_static_mask(settings), mask)
    assert read_colour_image(path).shape == (20, 40, 3)
    assert load_static_mask(_settings(static_mask_path=tmp_path / "missing.png")) is None


def test_timestamp_box_from_config():
    config = {"models": [{"name": "Ottica 4K", "projection": "perspective", "resolution": [1280, 720],
                          "timestamp_box": [0, 668, 380, 52]},
                         {"name": "Bad", "projection": "perspective", "timestamp_box": [0, 0, 0, 5]}],
              "cameras": [{"id": "o1", "model": "Ottica 4K"}, {"id": "o2", "model": "Bad"}]}
    warnings = []
    settings = load_camera_settings(config, warnings)
    assert settings["o1"].timestamp_box == (0, 668, 380, 52) and settings["o2"].timestamp_box is None
    assert any("no area" in w for w in warnings)
