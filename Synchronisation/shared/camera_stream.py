"""camera_stream.py – what pose-calibration capture needs from a live camera.

Matched structurally (no inheritance) by the existing RtpCameraStream and NdiCameraStream.
"""
from typing import Protocol

from gst_camera_stream import TimestampedFrame


class CameraStream(Protocol):
    camera_id: str
    name: str

    def get_buffer_snapshot(self) -> list[TimestampedFrame]: ...
    def latest_frame(self) -> TimestampedFrame | None: ...      # both streams have it; cheaper than a snapshot
