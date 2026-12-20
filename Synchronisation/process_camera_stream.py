"""
process_camera_stream.py – run one Insta 360 Pro2 stream in its own process.

Why
---
With 3 Instas + 2 Otticas + GUI in one Python process, ~10 threads take turns
holding Python's GIL, and every hand-off costs milliseconds. Measured
(docs/handoff_stream_performance.md): each Insta then delivers ~9-15 fps
instead of 30, although decoding alone keeps up. A separate process has its
own GIL, so the colleague's RTSP reader + decoder (RtpCameraStream, reused
as is) no longer compete with the rest of the app.

How a frame travels
-------------------
  child process                                 main app process
  ─────────────                                 ────────────────
  RtpCameraStream reader + decoder
  decoded frame ──convert/flip──► slot k of a ring of shared-memory frames
  ("frame", k, timestamps) ──────── pipe ──────► ProcessCameraStream
                                                 TimestampedFrame(frame = read-only
                                                 numpy view on slot k, no copy)

The ring has more slots than the main buffer holds frames, so a slot is only
reused about 1 s after its frame left the buffer. A consumer that keeps a
frame longer than that must copy it (the recorder and flash calibration
already do).

Clock: the child does not run its own NTP sync. The main app forwards its
NTPClock offset, so `now()` in the child equals `now()` in the main app.
`time.monotonic()` (capture_monotonic) is the same clock in every process on
Windows (QueryPerformanceCounter).

ProcessCameraStream offers the same methods and properties as
RtpCameraStream, so the aligner, flash calibration, metrics, GUI and
recorder use it unchanged. Turned on per camera model in config.json:
"separate_process": true.
"""

from __future__ import annotations

import collections
import multiprocessing
import os
import sys
import threading
import time
from multiprocessing import shared_memory
from typing import Callable, Optional

import av
import cv2
import numpy as np

from flash_calibrator import ROI
from gst_camera_stream import TimestampedFrame
from rtp_camera_stream import RtpCameraStream

# Slots the ring keeps on top of the main buffer, so a frame stays valid for
# about 1 s after it leaves the buffer.
SPARE_SLOTS = 30
# How often the child reports its status and the main app checks the clock.
STATUS_INTERVAL_S = 0.5
# How long stop() waits for the child to exit before terminating it
# (a clean stop measured 0.7-0.8 s with live Instas; a hung one never ends).
STOP_TIMEOUT_S = 3.0
# A child that sends nothing for this long is frozen: terminate it.
CHILD_SILENCE_LIMIT_S = 10.0


# ── Colour conversion (child side) ─────────────────────────────────────────

def convert_frame_to_bgr(frame: av.VideoFrame, destination: np.ndarray,
                         flip: bool, scratch: Optional[np.ndarray]) -> None:
    """Write `frame` as BGR into `destination` (an existing H×W×3 array).

    Writes into existing memory instead of allocating two new 22 MB arrays
    per frame like `to_ndarray("bgr24")` + `cv2.flip` do. For yuv420p, the
    Insta's format, OpenCV's I420 conversion matches PyAV's bgr24 output
    within 3 grey levels (measured on a live Insta frame: mean 0.85).
    `scratch` (same shape as destination) is needed only when flipping.
    """
    if frame.format.name == "yuv420p":
        i420_planes = frame.to_ndarray()          # (H*3/2, W): Y, then U, then V
        if flip:
            cv2.cvtColor(i420_planes, cv2.COLOR_YUV2BGR_I420, dst=scratch)
            cv2.flip(scratch, -1, dst=destination)
        else:
            cv2.cvtColor(i420_planes, cv2.COLOR_YUV2BGR_I420, dst=destination)
        return
    # Other formats (full-range yuvj420p, hardware nv12, ...): let PyAV
    # convert, which knows the colour range, then copy into place.
    bgr = frame.to_ndarray(format="bgr24")
    if flip:
        cv2.flip(bgr, -1, dst=destination)
    else:
        np.copyto(destination, bgr)


# ── Shared-memory ring of frames ───────────────────────────────────────────

class SharedFrameRingWriter:
    """Child side: a ring of H×W×3 frame slots in one shared-memory block."""

    def __init__(self, slot_count: int,
                 on_new_ring: Callable[[str, int, int, int], None]):
        self._slot_count = slot_count
        self._on_new_ring = on_new_ring
        self._memory: Optional[shared_memory.SharedMemory] = None
        self._slots: Optional[np.ndarray] = None
        self._frame_shape: Optional[tuple[int, int]] = None
        self._next_index = 0

    def prepare(self, height: int, width: int) -> None:
        """Create the ring for frames of this size (replaces any old ring)."""
        self.close()
        frame_bytes = height * width * 3
        self._memory = shared_memory.SharedMemory(
            create=True, size=self._slot_count * frame_bytes)
        self._slots = np.ndarray((self._slot_count, height, width, 3),
                                 dtype=np.uint8, buffer=self._memory.buf)
        # Touch every page once now, so the stream does not pay for
        # first-write page faults (~1-2 s for 4 GB, once, before connecting).
        self._slots.fill(0)
        self._frame_shape = (height, width)
        self._next_index = 0
        self._on_new_ring(self._memory.name, height, width, self._slot_count)

    def next_slot(self, height: int, width: int) -> tuple[int, np.ndarray]:
        """Return (index, writable array) of the slot to fill next."""
        if self._frame_shape != (height, width):
            self.prepare(height, width)
        index = self._next_index
        self._next_index = (index + 1) % self._slot_count
        return index, self._slots[index]

    def close(self) -> None:
        self._slots = None          # drop the views before closing the block
        if self._memory is not None:
            self._memory.close()    # the main app's handle keeps it alive
            self._memory = None
        self._frame_shape = None


class SharedFrameRingReader:
    """Main-app side: read-only numpy views on the slots of a child's ring."""

    def __init__(self, name: str, height: int, width: int, slot_count: int):
        self._memory = shared_memory.SharedMemory(name=name)
        self._slots = np.ndarray((slot_count, height, width, 3),
                                 dtype=np.uint8, buffer=self._memory.buf)
        # Consumers must never write into a frame: the child owns the pixels.
        self._slots.flags.writeable = False
        self.slot_count = slot_count

    def frame(self, index: int) -> np.ndarray:
        return self._slots[index]

    def close(self) -> None:
        self._slots = None
        try:
            self._memory.close()
        except BufferError:
            # A consumer still holds a frame view; the memory is released
            # when that view is garbage-collected.
            pass


# ── Child process ──────────────────────────────────────────────────────────

class _ForwardedClock:
    """Child side stand-in for NTPClock: time.time() + the main app's offset."""

    def __init__(self, offset: float):
        self._offset = offset

    def set_offset(self, offset: float) -> None:
        self._offset = offset

    def now(self) -> float:
        return time.time() + self._offset


class FramePublisher:
    """Child side: fills ring slots and tells the main app about each frame."""

    def __init__(self, send: Callable[[tuple], None], slot_count: int):
        self._send = send
        self.ring = SharedFrameRingWriter(
            slot_count, lambda name, h, w, n: send(("ring", name, h, w, n)))
        self.actual_fps = 0.0
        self._fps_count = 0
        self._fps_start = time.monotonic()

    def publish(self, slot_index: int, ntp_timestamp: float,
                capture_monotonic: float, sequence_number: int,
                timestamp_source: str) -> None:
        try:
            self._send(("frame", slot_index, ntp_timestamp, capture_monotonic,
                        sequence_number, timestamp_source))
        except (OSError, EOFError):
            return      # main app gone: run_camera_child notices and exits
        self._fps_count += 1
        elapsed = time.monotonic() - self._fps_start
        if elapsed >= 1.0:
            self.actual_fps = self._fps_count / elapsed
            self._fps_count = 0
            self._fps_start = time.monotonic()


class _SharedMemoryRtpStream(RtpCameraStream):
    """The colleague's RtpCameraStream, with frames going to the shared ring.

    Only `_decode_au` changes: it converts straight into a ring slot and
    publishes the slot instead of appending to its own buffer. RTSP, RTP
    reassembly, RTCP timestamps and reconnects are inherited unchanged.
    """

    def __init__(self, publisher: FramePublisher, **stream_settings):
        super().__init__(**stream_settings)
        self._publisher = publisher
        self._flip_scratch: Optional[np.ndarray] = None

    def _decode_au(self, codec_ctx: av.CodecContext, au_bytes: bytes,
                   rtp_ts: int, arrival_mono: float) -> None:
        try:
            frames = codec_ctx.decode(av.Packet(au_bytes))
        except Exception:
            return
        for frame in frames:
            try:
                slot_index, slot = self._publisher.ring.next_slot(
                    frame.height, frame.width)
                if self._flip and (self._flip_scratch is None
                                   or self._flip_scratch.shape != slot.shape):
                    self._flip_scratch = np.empty_like(slot)
                convert_frame_to_bgr(frame, slot, self._flip, self._flip_scratch)
            except Exception:
                continue
            ntp_ts, source = self._timestamp(rtp_ts, arrival_mono)
            self._seq += 1
            self._publisher.publish(slot_index, ntp_ts, arrival_mono,
                                    self._seq, source)
            self._actual_fps = self._publisher.actual_fps   # for the reader's own log line


def make_rtp_source(settings: dict, clock: _ForwardedClock,
                    publisher: FramePublisher):
    """Default frame source of a child: the Insta's RTSP stream."""
    return _SharedMemoryRtpStream(
        publisher,
        camera_id=settings["camera_id"],
        name=settings["name"],
        model=settings["model"],
        url=settings["url"],
        ntp_clock=clock,
        buffer_duration=0.5,     # unused: frames go to the shared ring
        target_fps=settings["target_fps"],
        flip=settings["flip"],
        decoder_backend=settings["decoder_backend"],
        hw_hwaccel=settings["hw_hwaccel"],
    )


def run_camera_child(settings: dict, to_main, from_main) -> None:
    """Entry point of the child process (one per camera)."""
    send_lock = threading.Lock()

    def send(message: tuple) -> None:
        with send_lock:
            to_main.send(message)

    clock = _ForwardedClock(settings["clock_offset"])
    publisher = FramePublisher(send, settings["slot_count"])
    expected_size = settings.get("expected_resolution")
    if expected_size:
        width, height = expected_size
        publisher.ring.prepare(height, width)
    source = settings["source_factory"](settings, clock, publisher)
    source.start()

    stop_status = threading.Event()

    def report_status() -> None:
        while not stop_status.wait(STATUS_INTERVAL_S):
            try:
                send(("status", bool(source.is_connected),
                      float(publisher.actual_fps), int(source.sr_count)))
            except (OSError, EOFError):
                return

    threading.Thread(target=report_status, daemon=True,
                     name=f"status-{settings['name']}").start()

    # Wait for orders. Stop on "stop", or when the main app is gone (checked
    # directly as well, so a crashed app never leaves this process behind).
    main_app = multiprocessing.parent_process()
    stop_requested = False
    try:
        while main_app is None or main_app.is_alive():
            if not from_main.poll(STATUS_INTERVAL_S):
                continue
            message = from_main.recv()
            if message[0] == "clock_offset":
                clock.set_offset(message[1])
            elif message[0] == "stop":
                stop_requested = True
                break
    except (EOFError, OSError):
        pass
    stop_status.set()

    # Observed live: RtpCameraStream.stop() sometimes never returns, stuck in
    # C code (the decoder shutdown) that holds the GIL, so no timeout in this
    # process can fire. Hence:
    #  - asked to stop: try the clean stop (RTSP TEARDOWN); if it hangs, the
    #    main app terminates this process after STOP_TIMEOUT_S;
    #  - main app gone: nobody would terminate us, so end now. The camera
    #    drops the RTSP session on its own.
    if stop_requested:
        source.stop()
    _end_this_process_now()


def _end_this_process_now() -> None:
    """Exit at once, without the normal interpreter and library clean-up.

    A normal exit (sys.exit, os._exit) ends in ExitProcess, which first runs
    every loaded library's clean-up and can block on the decoder's worker
    threads. TerminateProcess skips that. Nothing is lost: the camera is
    already stopped or abandoned, and the main app owns the shared memory.
    """
    if sys.platform == "win32":
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.TerminateProcess(ctypes.c_void_p(kernel32.GetCurrentProcess()), 0)
    os._exit(0)


# ── Main-app side ──────────────────────────────────────────────────────────

class ProcessCameraStream:
    """Main-app stand-in for RtpCameraStream; the stream runs in a child process.

    Same public methods and properties as RtpCameraStream. Display,
    calibration and dynamic delays stay here: they only change which
    buffered frame latest_frame() picks.
    """

    def __init__(
        self,
        camera_id: str,
        name: str,
        model: str,
        url: str,
        ntp_clock,
        buffer_duration: float = 5.0,
        target_fps: int = 30,
        display_delay_ms: float = 0.0,
        flip: bool = False,
        decoder_backend: str = "pyav",
        hw_hwaccel=None,
        expected_resolution: Optional[tuple[int, int]] = None,
        source_factory: Callable = make_rtp_source,
    ):
        self.camera_id = camera_id
        self.name = name
        self.model = model
        self.url = url
        self._clock = ntp_clock

        max_frames = int(buffer_duration * target_fps)
        self._child_settings = {
            "camera_id": camera_id, "name": name, "model": model, "url": url,
            "target_fps": target_fps, "flip": flip,
            "decoder_backend": decoder_backend, "hw_hwaccel": hw_hwaccel,
            "slot_count": max_frames + SPARE_SLOTS,
            "expected_resolution": expected_resolution,
            "source_factory": source_factory,
        }

        # Same attribute names as RtpCameraStream: the frame-selection
        # methods below are borrowed from it.
        self._display_delay_sec = max(0.0, float(display_delay_ms) / 1000.0)
        self._dynamic_delay_sec = 0.0
        self._calib_delay_sec = 0.0
        # Flash ROI, set from the GUI's "Set ROI" (RtpCameraStream has the same
        # attribute; without it Flash Calib crashed when an Insta had no ROI).
        self.roi = None
        self._buffer: collections.deque[TimestampedFrame] = collections.deque(
            maxlen=max_frames)
        self._lock = threading.Lock()
        self._connected = False
        self._actual_fps = 0.0
        self._last_timestamp = 0.0
        self._seq = 0
        self._ts_source = "host_ntp"
        self._sr_count = 0

        self._ring: Optional[SharedFrameRingReader] = None
        self._old_rings: list[SharedFrameRingReader] = []
        self._process: Optional[multiprocessing.Process] = None
        self._to_child = None
        self._to_child_lock = threading.Lock()   # stop() and the receiver both send
        self._from_child = None
        self._forwarded_offset = 0.0
        self._receiver: Optional[threading.Thread] = None
        self._stopping = threading.Event()
        self._restarts_left = 1
        # Longer than the child's start (new interpreter + filling the ring).
        self.silence_limit_s = CHILD_SILENCE_LIMIT_S

        self.roi: ROI | None = None

    # Frame selection and delays: the same code as RtpCameraStream, so both
    # modes pick the same frame from the same buffer.
    latest_frame = RtpCameraStream.latest_frame
    frame_at = RtpCameraStream.frame_at
    get_buffer_snapshot = RtpCameraStream.get_buffer_snapshot
    is_connected = RtpCameraStream.is_connected
    actual_fps = RtpCameraStream.actual_fps
    last_ntp_timestamp = RtpCameraStream.last_ntp_timestamp
    display_delay_sec = RtpCameraStream.display_delay_sec
    dynamic_delay_sec = RtpCameraStream.dynamic_delay_sec
    effective_delay_sec = RtpCameraStream.effective_delay_sec
    set_dynamic_delay = RtpCameraStream.set_dynamic_delay
    calib_delay_sec = RtpCameraStream.calib_delay_sec
    set_calibration_delay = RtpCameraStream.set_calibration_delay
    timestamp_source = RtpCameraStream.timestamp_source

    @property
    def sr_count(self) -> int:
        return self._sr_count

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def start(self) -> None:
        if self._receiver and self._receiver.is_alive():
            return
        self._stopping.clear()
        self._start_child()
        self._receiver = threading.Thread(
            target=self._receive_loop, daemon=True, name=f"RECV-{self.name}")
        self._receiver.start()

    def stop(self) -> None:
        self._stopping.set()
        self._send_to_child(("stop",))
        if self._process is not None:
            self._process.join(timeout=STOP_TIMEOUT_S)
            if self._process.is_alive():
                print(f"[{self.name}] child did not stop in "
                      f"{STOP_TIMEOUT_S:.0f} s, terminating", flush=True)
                self._process.terminate()
                self._process.join(timeout=2)
            self._process = None
        if self._receiver is not None:
            self._receiver.join(timeout=2)
            self._receiver = None
        with self._lock:
            self._buffer.clear()
        self._connected = False
        for ring in [self._ring, *self._old_rings]:
            if ring is not None:
                ring.close()
        self._ring = None
        self._old_rings = []

    def _start_child(self) -> None:
        spawn = multiprocessing.get_context("spawn")
        from_child, child_to_main = spawn.Pipe(duplex=False)
        main_to_child_reader, to_child = spawn.Pipe(duplex=False)
        settings = dict(self._child_settings, clock_offset=self._clock_offset())
        self._process = spawn.Process(
            target=run_camera_child,
            args=(settings, child_to_main, main_to_child_reader),
            daemon=True, name=f"camera-{self.camera_id}")
        self._process.start()
        # Keep only our ends of the pipes, so EOF is seen when the child dies.
        child_to_main.close()
        main_to_child_reader.close()
        self._from_child = from_child
        self._to_child = to_child
        self._forwarded_offset = settings["clock_offset"]
        print(f"[{self.name}] stream process started (pid {self._process.pid})",
              flush=True)

    def _clock_offset(self) -> float:
        return float(getattr(self._clock, "offset", 0.0))

    # ── Receiving from the child ───────────────────────────────────────────

    def _receive_loop(self) -> None:
        next_clock_check = time.monotonic()
        last_message_time = time.monotonic()
        while not self._stopping.is_set():
            try:
                if self._from_child.poll(STATUS_INTERVAL_S):
                    self._handle_message(self._from_child.recv())
                    last_message_time = time.monotonic()
                elif time.monotonic() - last_message_time > self.silence_limit_s:
                    self._terminate_silent_child()
                    raise EOFError("child silent")   # handled like a crash
            except (EOFError, OSError):
                if self._stopping.is_set():
                    break
                self._on_child_died()
                last_message_time = time.monotonic()
                if self._process is None:
                    break
                continue
            if time.monotonic() >= next_clock_check:
                next_clock_check = time.monotonic() + STATUS_INTERVAL_S
                self._forward_clock_offset()

    def _forward_clock_offset(self) -> None:
        offset = self._clock_offset()
        if offset != self._forwarded_offset and self._send_to_child(
                ("clock_offset", offset)):
            self._forwarded_offset = offset

    def _send_to_child(self, message: tuple) -> bool:
        """Send an order to the child; False if it is gone."""
        with self._to_child_lock:
            if self._to_child is None:
                return False
            try:
                self._to_child.send(message)
                return True
            except (OSError, EOFError):
                return False

    def _terminate_silent_child(self) -> None:
        """A child that sends nothing (not even its 0.5 s status) is frozen.

        Observed: the decoder teardown at the end of an RTSP session can hang
        holding the GIL, which would leave a frozen child that still looks
        connected.
        """
        print(f"[{self.name}] stream process silent for "
              f"{self.silence_limit_s:.0f} s, terminating it", flush=True)
        if self._process is not None:
            self._process.terminate()
            self._process.join(timeout=2)

    def _on_child_died(self) -> None:
        self._connected = False
        exit_code = self._process.exitcode if self._process else None
        print(f"[{self.name}] stream process ended unexpectedly "
              f"(exit code {exit_code})", flush=True)
        if self._restarts_left > 0:
            self._restarts_left -= 1
            print(f"[{self.name}] restarting the stream process", flush=True)
            self._start_child()
        else:
            print(f"[{self.name}] no restart left: camera stays disconnected",
                  flush=True)
            self._process = None

    def _handle_message(self, message: tuple) -> None:
        kind = message[0]
        if kind == "frame":
            self._add_frame(*message[1:])
        elif kind == "status":
            _, connected, actual_fps, sr_count = message
            self._connected = connected
            self._actual_fps = actual_fps
            self._sr_count = sr_count
        elif kind == "ring":
            _, name, height, width, slot_count = message
            if self._ring is not None:
                # Frames in the buffer still point into the old ring.
                self._old_rings.append(self._ring)
            self._ring = SharedFrameRingReader(name, height, width, slot_count)

    def _add_frame(self, slot_index: int, ntp_timestamp: float,
                   capture_monotonic: float, sequence_number: int,
                   timestamp_source: str) -> None:
        if self._ring is None or not 0 <= slot_index < self._ring.slot_count:
            return
        frame = TimestampedFrame(
            frame=self._ring.frame(slot_index),
            ntp_timestamp=ntp_timestamp,
            capture_monotonic=capture_monotonic,
            sequence_number=sequence_number,
            timestamp_source=timestamp_source,
            confidence="medium" if timestamp_source == "rtcp_sr" else "low",
            stream_pts_ms=-1.0,
        )
        with self._lock:
            self._buffer.append(frame)
            self._ts_source = timestamp_source
        self._last_timestamp = ntp_timestamp
        self._seq = sequence_number
