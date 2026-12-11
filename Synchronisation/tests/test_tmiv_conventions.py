"""Phase 4.1: TMIV camera parameters and sequence json (U23) + the real-renderer check (5.6.1,
only with PFE_TMIV=1: needs the TMIV build of config.json)."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tmiv.tmiv_conventions import (OPENCV_FROM_TMIV, build_sequence_config, build_tmiv_camera, choose_near,
                                   depth_to_tmiv_levels, opencv_pose_to_tmiv, rotation_from_euler)
from tmiv.tmiv_synthetic_test import make_entry, opencv_pose, run_synthetic_tmiv_test
from tmiv.tmiv_tools import TmivToolPaths


def test_axes_and_euler_round_trip():
    # an OpenCV camera looking along world +x (forward), image right = world −y, image down = world −z
    looking_forward = np.eye(4)
    looking_forward[:3, :3] = OPENCV_FROM_TMIV.T
    position, rotation, warnings = opencv_pose_to_tmiv(looking_forward)
    assert rotation == pytest.approx([0, 0, 0], abs=1e-9) and not warnings
    for angles in ([30, -10, 5], [-170, 45, -60], [90, 0, 0]):
        _, back, warnings = opencv_pose_to_tmiv(opencv_pose([1, 2, 3], *angles))
        assert back == pytest.approx(angles, abs=1e-9) and not warnings
    left = opencv_pose([0, 0, 0], 90, 0, 0)                     # yaw +90° = looking along world +y (left)
    assert left[:3, :3] @ [0, 0, 1] == pytest.approx([0, 1, 0])
    assert opencv_pose_to_tmiv(opencv_pose([0, 0, 0], 0, 89.5, 0))[2]   # near-vertical warned


def test_camera_entries_and_sequence():
    pano = make_entry("insta", "equirect", (3840, 1920), opencv_pose([0.5, 0, 1.2], 10))
    pinhole = make_entry("ottica", "perspective", (1280, 720), opencv_pose([2, 1, 1.5], -30, -5),
                         {"fx": 804.2, "fy": 801.4, "cx": 618.7, "cy": 337.1})
    erp, _ = build_tmiv_camera(pano, 0.6)
    assert (erp["Projection"], erp["Hor_range"], erp["Ver_range"], erp["Resolution"]) == \
        ("Equirectangular", [-180.0, 180.0], [-90.0, 90.0], [3840, 1920])
    assert erp["Depth_range"] == [0.6, "inf"] and erp["HasInvalidDepth"] and erp["BitDepthDepth"] == 16
    persp, _ = build_tmiv_camera(pinhole, 2.0)
    assert persp["Focal"] == [804.2, 801.4] and persp["Principle_point"] == [618.7, 337.1]   # as is, no +0.5
    odd = make_entry("odd", "perspective", (641, 360), opencv_pose([0, 0, 0]), {"fx": 1, "fy": 1, "cx": 1, "cy": 1})
    assert "not even" in build_tmiv_camera(odd, 1.0)[1][0]
    sequence = build_sequence_config([erp, persp], 30, 23, "T01")
    assert sequence["sourceCameraNames"] == ["insta", "ottica"] and sequence["Frames_number"] == 23
    assert sequence["BoundingBox_center"] == pytest.approx([1.25, 0.5, 1.35])
    json.dumps(sequence)                                         # plain JSON ("inf" is a string)
    with pytest.raises(ValueError):
        build_sequence_config([erp], 29.97, 10, "T01")


def test_near_and_levels():
    depth = np.full((10, 4, 4), 5.0)
    depth[:, 0, 0] = 1.0
    valid = np.ones_like(depth, bool)
    assert choose_near(depth, valid) == pytest.approx(0.9 * np.percentile(depth, 0.5))
    levels = depth_to_tmiv_levels(np.array([[1.0, 2.0, 0.5, 1000.0, np.nan]]), np.ones((1, 5), bool), 1.0)
    assert levels.tolist() == [[65535, 32768, 65535, 0, 0]]     # half way, clipped closer than near, ≥ 999 m, NaN


@pytest.mark.skipif(os.environ.get("PFE_TMIV") != "1", reason="real TMIV: set PFE_TMIV=1")
def test_5_6_1_conventions_through_the_real_renderer(tmp_path):
    config = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text(encoding="utf-8"))
    result = run_synthetic_tmiv_test(TmivToolPaths.from_config(config), tmp_path)
    print("\n" + result.message)
    assert result.passed, result.message
