"""rig.json and rig_camera_choices.json save → load (step 3, 2026-12-10)."""
import json

import numpy as np

from shared.camera_rig import CameraChoice, CameraRig, CameraRigEntry, DepthReference, RigCameraChoices
from shared.image_preparation import ImagePreparationRecord


def _rig(folder):
    record = ImagePreparationRecord("insta360_pro2_1", (3840, 1920), None, (0, 0, 3840, 1920), (1036, 518),
                                    3840 / 1036, 1920 / 518, False, ["a note"])
    pose = np.eye(4); pose[:3, 3] = [1.5, -0.25, 2.0]
    entry = CameraRigEntry(
        camera_id="insta360_pro2_1", name="Insta 1", projection="equirect", preparation_fingerprint="abc123",
        texture_resolution=(3840, 1920), source_resolution=(3840, 1920), intrinsics=None,
        lat_range_deg=(90.0, -90.0), camera_to_world=pose,
        depth_reference=DepthReference(folder / "estimate", "panoramas", 0, "radial", record, 1.07, 0.8, 9.5),
        valid_mask_path=folder / "masks" / "insta360_pro2_1.png",
        calibration_still_path=folder / "frames" / "insta360_pro2_1.png",
        preparation={"flip": True, "stereo_eye": None, "eye_rows": None, "lens_profile": None})
    ottica = CameraRigEntry(
        camera_id="ottica_4k_1", name="Ottica 1", projection="perspective", preparation_fingerprint="def456",
        texture_resolution=(1280, 720), source_resolution=(1280, 720),
        intrinsics={"fx": 980.0, "fy": 981.0, "cx": 640.0, "cy": 360.0, "source": "vggt"},
        lat_range_deg=None, camera_to_world=np.eye(4),
        depth_reference=DepthReference(folder / "estimate", "otticas", 0, "planar", record, 1.2, 0.5, 7.0),
        valid_mask_path=folder / "masks" / "ottica_4k_1.png", calibration_still_path=folder / "frames" / "ottica_4k_1.png")
    return CameraRig("session_1", -1.9, "insta360_pro2_1", [entry, ottica], {"k": 1.07, "R_L": np.eye(3)})


def test_rig_save_load_round_trip(tmp_path):
    rig = _rig(tmp_path)
    path = tmp_path / "rig.json"
    rig.save(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["world"]["origin_camera"] == "insta360_pro2_1" and data["cameras"][0]["valid_mask"] == "masks/insta360_pro2_1.png"
    assert data["cameras"][0]["ver_range"] == [-90.0, 90.0] and "intrinsics" not in data["cameras"][0]
    loaded = CameraRig.load(path)
    original, back = rig.entry("insta360_pro2_1"), loaded.entry("insta360_pro2_1")
    assert np.array_equal(back.camera_to_world, original.camera_to_world)
    assert back.depth_reference.model_record == original.depth_reference.model_record
    assert back.valid_mask_path == original.valid_mask_path and back.preparation == original.preparation
    assert back.preparation_fingerprint == "abc123" and back.lat_range_deg == (90.0, -90.0)
    assert loaded.entry("ottica_4k_1").intrinsics["fy"] == 981.0 and loaded.floor_z == -1.9
    assert np.allclose(loaded.alignment["R_L"], np.eye(3))


def test_camera_choices_default_included_and_round_trip(tmp_path):
    rig_path = tmp_path / "rig.json"
    assert RigCameraChoices.load(rig_path).is_included("suometry")
    choices = RigCameraChoices({"suometry": CameraChoice(False, "worse leave-one-out", "2026-12-10", "leave-one-out 5.6.3")})
    choices.save(rig_path)
    loaded = RigCameraChoices.load(rig_path)
    assert not loaded.is_included("suometry") and loaded.is_included("insta360_pro2_1")
    assert (tmp_path / "rig_camera_choices.json").is_file()
