"""A stand-in camera for the child process in tests: small synthetic frames at ~30 fps.

Lives in its own module (not in the test file) so the spawned child can import it by name.
Each frame's pixels all equal sequence_number % 256, so a test can check it got the right slot.
"""
import threading
import time

FRAME_HEIGHT = 24
FRAME_WIDTH = 32


class FakeCameraSource:
    is_connected = True
    sr_count = 7

    def __init__(self, settings, clock, publisher):
        self._clock = clock
        self._publisher = publisher
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._produce, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)

    def _produce(self):
        sequence_number = 0
        while not self._stop.wait(1 / 30):
            sequence_number += 1
            slot_index, slot = self._publisher.ring.next_slot(FRAME_HEIGHT, FRAME_WIDTH)
            slot[:] = sequence_number % 256
            self._publisher.publish(slot_index, self._clock.now(), time.monotonic(),
                                    sequence_number, "rtcp_sr")


def make_fake_source(settings, clock, publisher):
    return FakeCameraSource(settings, clock, publisher)


class FrozenCameraSource:
    """A camera process that freezes: no frames, and its status report blocks forever."""
    sr_count = 0

    def __init__(self, settings, clock, publisher):
        pass

    @property
    def is_connected(self):
        threading.Event().wait()     # never returns, like the decoder teardown hang

    def start(self):
        pass

    def stop(self):
        pass


def make_frozen_source(settings, clock, publisher):
    return FrozenCameraSource(settings, clock, publisher)


def run_main_app_that_vanishes(child_pid_queue):
    """Plays a main app that crashes: starts a camera process, reports its pid, exits abruptly."""
    import os
    from process_camera_stream import ProcessCameraStream

    class Clock:
        offset = 0.0
        def now(self): return time.time()

    stream = ProcessCameraStream(camera_id="cam", name="Cam", model="m", url="unused", ntp_clock=Clock(),
                                 buffer_duration=1.0, target_fps=10, source_factory=make_fake_source)
    stream.start()
    deadline = time.monotonic() + 20
    while stream._seq < 5 and time.monotonic() < deadline:
        time.sleep(0.1)
    child_pid_queue.put(stream._process.pid)
    time.sleep(0.5)
    os._exit(0)          # no stop(): the camera process must notice on its own
