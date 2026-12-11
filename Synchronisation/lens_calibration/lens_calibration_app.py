"""
lens_calibration_app.py – separate app for lens calibration (intrinsics, block 0).

It lives in its own folder (Synchronisation/lens_calibration/) but uses the main app's
modules and config.json (one folder up). Run it with the app's Python, e.g. from Synchronisation:
    ..\\..\\app_venv314\\Scripts\\python.exe lens_calibration\\lens_calibration_app.py

It reads config.json, opens only the ENABLED PERSPECTIVE cameras (the Otticas), and shows
the IntrinsicsToolWindow. Saving a profile writes lens_profiles/<camera_id>.json and sets
the camera's "lens_profile" in config.json: restart the main app afterwards so it reads it.
It can run while the main app runs (an NDI source accepts several receivers).

Timestamps don't matter here, so the cameras get a plain local clock (no NTP sync wait).
"""
import ctypes
import os
import sys
import threading
import time
import traceback

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

APP_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # Synchronisation/
if sys.path[0] != APP_FOLDER:
    sys.path.insert(0, APP_FOLDER)

# NDI DLLs, same search as main.py (portable package folder, then next to the script)
for _candidate in (os.path.join(APP_FOLDER, "..", "ndi"), APP_FOLDER):
    if os.path.isfile(os.path.join(_candidate, "Processing.NDI.Lib.x64.dll")):
        _candidate = os.path.normpath(_candidate)
        os.add_dll_directory(_candidate)
        os.environ["PATH"] = _candidate + os.pathsep + os.environ.get("PATH", "")
        break

# The camera modules (NDIlib) MUST be imported before PyQt5: the other way round the
# process dies with an access violation when NDIlib loads (checked 2026-12-10, ndi-python
# on Python 3.14). main.py has the same order.
from ndi_camera_stream import NdiCameraStream  # noqa: E402
from rtp_camera_stream import RtpCameraStream  # noqa: E402
from PyQt5.QtWidgets import QApplication, QMessageBox  # noqa: E402

import config  # noqa: E402
from intrinsics.intrinsics_tool_window import IntrinsicsToolWindow  # noqa: E402
from shared.camera_settings import load_camera_settings  # noqa: E402

STREAM_BUFFER_S = 1.0            # the tool only needs the latest frame
STOP_WAIT_S = 3.0                # a camera that does not stop in time is left behind on exit


class LocalClock:
    """Stand-in for NTPClock: lens calibration needs no absolute timestamps."""
    offset = 0.0

    def now(self) -> float:
        return time.time()


def create_perspective_streams(configs: dict, settings: dict) -> list:
    clock = LocalClock()
    streams = []
    for camera in configs.get("cameras", []):
        camera_id = camera.get("id")
        if not camera.get("enabled", True) or camera_id not in settings or settings[camera_id].projection != "perspective":
            continue
        model = camera.get("model", "")
        common = dict(camera_id=camera_id, name=camera.get("name", camera_id), model=model, ntp_clock=clock,
                      buffer_duration=STREAM_BUFFER_S, target_fps=configs.get("TARGET_FPS", 30),
                      flip=bool(camera.get("flip", False)))
        if camera.get("protocol") == "ndi":
            stream = NdiCameraStream(ndi_url=camera["url"], ndi_bandwidth=config.get_model_attribute(configs, model, "bandwidth"),
                                     **common)
        elif camera.get("protocol") == "rtsp":
            stream = RtpCameraStream(url=camera["url"], decoder_backend=config.get_model_attribute(configs, model, "decoder"),
                                     hw_hwaccel=config.get_model_attribute(configs, model, "hw_accel"), **common)
        else:
            print(f"[Lens] {camera_id}: protocol {camera.get('protocol')!r} not supported, skipped", flush=True)
            continue
        streams.append(stream)
    return streams


def stop_streams(streams: list) -> None:
    threads = [threading.Thread(target=stream.stop, daemon=True) for stream in streams]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=STOP_WAIT_S)


def end_process(exit_code: int) -> None:
    """Ends the process at once. After NDI receivers were used, a normal exit (even os._exit)
    hangs in the NDI library's unload (measured 2026-12-10: > 40 s, vs 0 s this way)."""
    sys.stdout.flush()
    sys.stderr.flush()
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel32.TerminateProcess(kernel32.GetCurrentProcess(), exit_code)


def main() -> int:
    sys.excepthook = lambda *exc: traceback.print_exception(*exc)
    app = QApplication(sys.argv)
    configs = config.load_config_json()
    warnings: list[str] = []
    settings = load_camera_settings(configs, warnings)
    for warning in warnings:
        print(f"[Config] {warning}", flush=True)
    streams = create_perspective_streams(configs, settings)
    if not streams:
        QMessageBox.warning(None, "Lens calibration", "No enabled perspective camera in config.json.")
        return 1
    for stream in streams:
        stream.start()
    window = IntrinsicsToolWindow({stream.camera_id: stream for stream in streams}, settings)
    window.show()
    exit_code = app.exec_()
    stop_streams(streams)
    return exit_code


if __name__ == "__main__":
    end_process(main())
