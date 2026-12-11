import json
from pathlib import Path

from shared.camera_settings import APP_FOLDER, load_camera_settings

MODELS = [
    {"name": "Ottica 4K", "bandwidth": "highest", "projection": "perspective", "resolution": [1280, 720]},
    {"name": "Insta 360 Pro2", "bandwidth": "", "projection": "equirect", "resolution": [3840, 1920]},
    {"name": "Suometry", "bandwidth": "", "projection": "equirect_stereo_tb", "resolution": None},
]


def camera(camera_id, model, protocol="rtsp", **extra):
    entry = {"id": camera_id, "name": camera_id.title(), "model": model, "protocol": protocol, "flip": False}
    entry.update(extra)
    return entry


def test_real_config_loads_every_camera_without_warnings():
    config = json.loads((APP_FOLDER / "config.json").read_text(encoding="utf-8"))
    warnings = []
    settings = load_camera_settings(config, warnings)
    assert warnings == []
    assert set(settings) == {c["id"] for c in config["cameras"]}
    assert settings["insta360_pro2_1"].projection == "equirect"
    assert settings["insta360_pro2_1"].resolution == (3840, 1920)
    assert settings["ottica_4k_1"].ndi_bandwidth == "highest"
    assert settings["ottica_4k_1"].lat_top_deg is None
    assert settings["suometry"].stereo_eye == "top"


def test_defaults_and_warnings_for_missing_fields():
    config = {"models": MODELS, "cameras": [
        camera("pano", "Insta 360 Pro2"),                       # no lat range
        camera("stereo", "Suometry"),                           # no stereo_eye
        camera("unknown_model", "Nope"),
        {"name": "no id"},
    ]}
    warnings = []
    settings = load_camera_settings(config, warnings)
    assert settings["pano"].lat_top_deg == 90.0 and settings["pano"].lat_bottom_deg == -90.0
    assert settings["stereo"].stereo_eye == "top"
    assert settings["unknown_model"].projection == "perspective"
    assert "no id" not in [s.name for s in settings.values()]
    assert len(warnings) == 2 + 2 + 1 + 1 + 1   # 2 lat (pano) + 2 lat (stereo) + eye + model + no id


def test_ndi_bandwidth_only_for_ndi_cameras():
    config = {"models": MODELS, "cameras": [camera("cam", "Ottica 4K", protocol="ndi"),
                                            camera("cam_rtsp", "Ottica 4K", protocol="rtsp")]}
    settings = load_camera_settings(config)
    assert settings["cam"].ndi_bandwidth == "highest"
    assert settings["cam_rtsp"].ndi_bandwidth is None


def test_fingerprint_changes_with_pixels_not_with_name(tmp_path: Path):
    base = camera("pano", "Insta 360 Pro2", lat_top_deg=90, lat_bottom_deg=-90)
    def fingerprint(**changes):
        entry = dict(base, **changes)
        return load_camera_settings({"models": MODELS, "cameras": [entry]}, app_folder=tmp_path)["pano"].preparation_fingerprint()

    reference = fingerprint()
    assert fingerprint(name="Renamed") == reference
    assert fingerprint(flip=True) != reference
    assert fingerprint(lat_bottom_deg=-60) != reference

    mask = tmp_path / "static_masks" / "pano.png"
    assert fingerprint(static_mask="static_masks/pano.png") != reference          # named but missing
    mask.parent.mkdir()
    mask.write_bytes(b"first mask")
    with_mask = fingerprint(static_mask="static_masks/pano.png")
    mask.write_bytes(b"repainted mask")
    assert fingerprint(static_mask="static_masks/pano.png") != with_mask          # file content counts


def test_duplicate_id_warns():
    warnings = []
    load_camera_settings({"models": MODELS, "cameras": [camera("a", "Ottica 4K"), camera("a", "Ottica 4K")]},
                         warnings)
    assert any("twice" in w for w in warnings)
