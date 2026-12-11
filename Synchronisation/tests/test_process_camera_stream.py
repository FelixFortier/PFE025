"""Tests for process_camera_stream: colour conversion, the shared ring, and the main-app stand-in."""
import ctypes
import multiprocessing
import sys
import time

import av
import cv2
import numpy as np
import pytest

from fake_camera_source import (FRAME_HEIGHT, FRAME_WIDTH, make_fake_source,
                                make_frozen_source, run_main_app_that_vanishes)
from process_camera_stream import (ProcessCameraStream, SharedFrameRingReader,
                                   SharedFrameRingWriter, convert_frame_to_bgr)


class StubClock:
    """Stands in for NTPClock: only `offset` and `now()` are used."""

    def __init__(self, offset=0.0):
        self.offset = offset

    def now(self):
        return time.time() + self.offset


def make_stream(**overrides):
    settings = dict(camera_id="cam", name="Cam", model="Insta 360 Pro2", url="rtsp://unused",
                    ntp_clock=StubClock(), buffer_duration=1.0, target_fps=10)
    settings.update(overrides)
    return ProcessCameraStream(**settings)


def synthetic_yuv420p_frame(height=64, width=96):
    rng = np.random.default_rng(0)
    bgr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    bgr = cv2.GaussianBlur(bgr, (7, 7), 0)     # smooth, like a real image
    return av.VideoFrame.from_ndarray(bgr, format="bgr24").reformat(format="yuv420p")


@pytest.mark.parametrize("flip", [False, True])
def test_conversion_into_existing_array_matches_pyav_bgr(flip):
    frame = synthetic_yuv420p_frame()
    expected = frame.to_ndarray(format="bgr24")
    if flip:
        expected = cv2.flip(expected, -1)
    destination = np.zeros_like(expected)
    convert_frame_to_bgr(frame, destination, flip, np.empty_like(expected))
    assert np.abs(destination.astype(int) - expected.astype(int)).max() <= 3


def test_ring_reader_sees_what_the_writer_wrote_and_cannot_write():
    announced = []
    writer = SharedFrameRingWriter(4, lambda *ring: announced.append(ring))
    index, slot = writer.next_slot(8, 10)
    slot[:] = 42
    reader = SharedFrameRingReader(*announced[0])
    try:
        assert reader.frame(index).shape == (8, 10, 3)
        assert (reader.frame(index) == 42).all()
        with pytest.raises(ValueError):
            reader.frame(index)[0, 0, 0] = 1
        # The ring wraps around after slot_count frames.
        assert [writer.next_slot(8, 10)[0] for _ in range(4)] == [1, 2, 3, 0]
    finally:
        reader.close()
        writer.close()


def test_messages_fill_the_buffer_and_frames_are_selected_like_rtp_stream():
    stream = make_stream()
    writer = SharedFrameRingWriter(
        stream._child_settings["slot_count"],
        lambda *ring: stream._handle_message(("ring", *ring)))
    try:
        for sequence_number in range(1, 6):
            index, slot = writer.next_slot(4, 4)
            slot[:] = sequence_number
            stream._handle_message(("frame", index, 1000.0 + sequence_number * 0.1,
                                    50.0 + sequence_number * 0.1, sequence_number, "rtcp_sr"))
        stream._handle_message(("status", True, 29.5, 3))

        latest = stream.latest_frame()
        assert latest.sequence_number == 5 and (latest.frame == 5).all()
        assert latest.confidence == "medium"
        assert stream.frame_at(1000.3, tolerance=0.01).sequence_number == 3
        assert stream.frame_at(2000.0) is None
        assert len(stream.get_buffer_snapshot()) == 5
        assert (stream.is_connected, stream.actual_fps, stream.sr_count) == (True, 29.5, 3)
        assert stream.last_ntp_timestamp == pytest.approx(1000.5)
        assert stream.timestamp_source == "rtcp_sr"

        # A calibration delay of 0.2 s picks the frame captured 0.2 s before the newest one.
        stream.set_calibration_delay(0.2)
        assert stream.latest_frame().sequence_number == 3
        assert stream.effective_delay_sec == pytest.approx(0.2)
    finally:
        stream.stop()
        writer.close()


def test_frame_for_an_unknown_slot_is_ignored():
    stream = make_stream()
    stream._handle_message(("frame", 0, 1.0, 1.0, 1, "host_ntp"))   # no ring announced yet
    assert stream.latest_frame() is None


def test_child_process_streams_frames_and_follows_the_main_clock():
    clock = StubClock(offset=100.0)
    stream = make_stream(ntp_clock=clock, source_factory=make_fake_source)
    stream.start()
    try:
        deadline = time.monotonic() + 20          # includes the child's interpreter start
        while stream._seq < 10 and time.monotonic() < deadline:
            time.sleep(0.1)
        assert stream._seq >= 10, "no frames from the child process"

        latest = stream.latest_frame()
        assert latest.frame.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
        assert (latest.frame == latest.sequence_number % 256).all()
        assert abs(latest.ntp_timestamp - clock.now()) < 1.0

        # The child picks up a new NTP offset from the main app.
        clock.offset = 200.0
        time.sleep(1.5)
        assert abs(stream.latest_frame().ntp_timestamp - clock.now()) < 1.0
        assert stream.is_connected and stream.sr_count == 7
    finally:
        process = stream._process
        stream.stop()
    assert not process.is_alive()


def test_a_silent_child_is_terminated_restarted_once_then_given_up():
    stream = make_stream(source_factory=make_frozen_source)
    stream.silence_limit_s = 2.0
    stream.start()
    first_child = stream._process
    try:
        deadline = time.monotonic() + 30
        while stream._process is not None and time.monotonic() < deadline:
            time.sleep(0.2)
        assert stream._process is None, "the frozen child was not given up"
        assert stream._restarts_left == 0
        assert not first_child.is_alive()
        assert not stream.is_connected
    finally:
        stream.stop()


def wait_for_process_exit(pid, timeout_s):
    """True if the Windows process `pid` ends within timeout_s; kills it otherwise (no leftovers)."""
    k32 = ctypes.WinDLL("kernel32")
    k32.OpenProcess.restype = ctypes.c_void_p
    handle = k32.OpenProcess(0x00100000 | 0x0001, False, pid)   # SYNCHRONIZE | PROCESS_TERMINATE
    if not handle:
        return True                                              # already gone
    try:
        ended = k32.WaitForSingleObject(ctypes.c_void_p(handle), int(timeout_s * 1000)) == 0
        if not ended:
            k32.TerminateProcess(ctypes.c_void_p(handle), 1)
        return ended
    finally:
        k32.CloseHandle(ctypes.c_void_p(handle))


@pytest.mark.skipif(sys.platform != "win32", reason="uses the Windows process API")
def test_camera_process_exits_when_the_main_app_crashes():
    spawn = multiprocessing.get_context("spawn")
    child_pid_queue = spawn.Queue()
    main_app = spawn.Process(target=run_main_app_that_vanishes, args=(child_pid_queue,))
    main_app.start()
    camera_pid = child_pid_queue.get(timeout=40)
    main_app.join(timeout=10)
    assert wait_for_process_exit(camera_pid, timeout_s=10), "camera process outlived the main app"
