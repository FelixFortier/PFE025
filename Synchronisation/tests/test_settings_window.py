"""Settings dialog: edits to several cameras/models before Apply must all be kept (bug: only the last one was)."""
import copy
import json

import pytest

PyQt5 = pytest.importorskip("PyQt5")
from PyQt5.QtWidgets import QApplication

import config
import settings_window

CONFIG = {
    "NTP_SERVER": "pool.ntp.org", "NTP_SYNC_INTERVAL_SEC": 30, "TARGET_FPS": 30, "SYNC_BUFFER_SEC": 5.0,
    "JITTER_WINDOW_SIZE": 30, "PLAYOUT_DELAY_MS": 0,
    "models": [{"name": "M1", "bandwidth": "", "decoder": "", "hw_accel": "", "projection": "perspective", "resolution": [64, 36]},
               {"name": "M2", "bandwidth": "", "decoder": "", "hw_accel": "", "projection": "equirect"}],
    "cameras": [{"id": f"c{i}", "name": f"Cam {i}", "model": "M1", "ip": "", "protocol": "rtsp", "url": "",
                 "flip": False, "display_delay_ms": 0, "enabled": True, "lat_top_deg": None} for i in range(3)],
}


@pytest.fixture
def dialog(monkeypatch):
    app = QApplication.instance() or QApplication([])
    saved = {}
    monkeypatch.setattr(config, "load_config_json", lambda: copy.deepcopy(CONFIG))
    monkeypatch.setattr(config, "full_update_config_file", lambda c: saved.update(json.loads(json.dumps(c))))
    d = settings_window.SettingsDialog()
    yield d, saved
    d.deleteLater()


def test_flip_edits_on_several_cameras_are_all_saved(dialog):
    d, saved = dialog
    tab = d.cameras_tab
    for row in (0, 2):
        tab.list_cameras.setCurrentRow(row)
        tab.flip.setChecked(True)
    tab.list_cameras.setCurrentRow(1)        # end on an unedited camera
    d.apply()
    assert [c["flip"] for c in saved["cameras"]] == [True, False, True]
    assert saved["cameras"][0]["lat_top_deg"] is None      # unknown keys are kept


def test_rename_then_switch_keeps_name_and_list(dialog):
    d, saved = dialog
    tab = d.models_tab
    tab.list_models.setCurrentRow(0)
    tab.name.setText("M1 renamed")
    tab.list_models.setCurrentRow(1)
    tab.bandwidth.setText("highest")
    d.apply()
    assert [m["name"] for m in saved["models"]] == ["M1 renamed", "M2"]
    assert saved["models"][1]["bandwidth"] == "highest"
    assert saved["models"][0]["resolution"] == [64, 36]
    assert tab.list_models.item(0).text() == "M1 renamed"


def test_remove_does_not_write_the_form_into_the_next_camera(dialog):
    d, saved = dialog
    tab = d.cameras_tab
    tab.list_cameras.setCurrentRow(1)
    tab.name.setText("edited then removed")
    tab.btn_remove.click()
    d.apply()
    assert [c["id"] for c in saved["cameras"]] == ["c0", "c2"]
    assert [c["name"] for c in saved["cameras"]] == ["Cam 0", "Cam 2"]
