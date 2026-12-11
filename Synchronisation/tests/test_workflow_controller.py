"""Step 5: WorkflowController / StepRunnerThread (Qt offscreen, temporary folders, no GPU or cameras)."""
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QThread
from PyQt5.QtWidgets import QApplication

from shared.external_tool_runner import ExternalToolRunner
from workflow.workflow_controller import StepState, WorkflowController, WorkflowStep, compute_step_states

APP = QApplication.instance() or QApplication([])


class FakeSessionFolder:
    """StepFolder with three steps: capture → estimate → align (one output file each)."""
    ORDER = ["capture", "estimate", "align"]

    def __init__(self, path: Path):
        self.path = Path(path)
        self.archived_after = []

    def output(self, step_id: str) -> Path:
        return self.path / f"{step_id}.txt"

    def completed_steps(self):
        return [s for s in self.ORDER if self.output(s).exists()]

    def archive_outputs_after(self, step_id: str) -> None:
        self.archived_after.append(step_id)
        discarded = self.path / "_discarded"
        discarded.mkdir(exist_ok=True)
        for later in self.ORDER[self.ORDER.index(step_id) + 1:]:
            if self.output(later).exists():
                shutil.move(str(self.output(later)), str(discarded / self.output(later).name))

    def steps(self):
        previous = {"capture": [], "estimate": [self.output("capture")], "align": [self.output("estimate")]}
        return [WorkflowStep(s, s.title(), lambda s=s: previous[s], lambda s=s: [self.output(s)]) for s in self.ORDER]


def _write(path: Path, text="x", mtime=None):
    path.write_text(text)
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def _wait_until(condition, seconds=20.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        APP.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


class Recorder:
    def __init__(self, controller):
        self.events = []
        self.threads = []
        controller.step_progress.connect(lambda s, p, m: self.events.append(("progress", s, p, m)))
        controller.step_log.connect(lambda s, line: self.events.append(("log", s, line)))
        controller.step_finished.connect(self._ended("finished"))
        controller.step_failed.connect(self._ended("failed"))
        controller.step_cancelled.connect(self._ended("cancelled"))

    def _ended(self, kind):
        def slot(*args):
            self.threads.append(QThread.currentThread() == APP.thread())
            self.events.append((kind,) + args)
        return slot

    def ended(self):
        return [e for e in self.events if e[0] in ("finished", "failed", "cancelled")]


def test_states_come_from_files(tmp_path):
    folder = FakeSessionFolder(tmp_path)
    steps = folder.steps()
    assert compute_step_states(steps) == {"capture": StepState.AVAILABLE, "estimate": StepState.LOCKED,
                                          "align": StepState.LOCKED}
    _write(folder.output("capture"), mtime=1000)
    _write(folder.output("estimate"), mtime=2000)
    states = compute_step_states(steps, running_step_id="align")
    assert states == {"capture": StepState.COMPLETED, "estimate": StepState.COMPLETED, "align": StepState.RUNNING}
    _write(folder.output("capture"), mtime=3000)                       # capture redone after estimate
    assert compute_step_states(steps)["estimate"] == StepState.STALE
    no_outputs = WorkflowStep("look", "Look", lambda: [], lambda: [])
    assert compute_step_states([no_outputs]) == {"look": StepState.AVAILABLE}


def test_run_reports_progress_and_finishes_on_the_gui_thread(tmp_path):
    folder = FakeSessionFolder(tmp_path)
    controller = WorkflowController(folder.steps(), folder)
    recorder = Recorder(controller)

    def capture_job(progress):
        progress(50, "half")
        progress.log("a raw line")
        _write(folder.output("capture"))
        progress(150, "clamped")
        return "result!"
    started, reason = controller.run("capture", capture_job)
    assert started and controller.states["capture"] == StepState.RUNNING
    assert controller.run("capture", capture_job) == (False, "'Capture' is still running")
    assert _wait_until(lambda: recorder.ended())
    assert recorder.ended() == [("finished", "capture", "result!")]
    assert ("progress", "capture", 50, "half") in recorder.events
    assert ("progress", "capture", 100, "clamped") in recorder.events
    assert ("log", "capture", "a raw line") in recorder.events
    assert recorder.threads == [True]
    assert controller.states["capture"] == StepState.COMPLETED and controller.states["estimate"] == StepState.AVAILABLE
    assert not controller.is_running()


def test_a_locked_step_is_refused_and_a_failing_job_is_reported(tmp_path):
    folder = FakeSessionFolder(tmp_path)
    controller = WorkflowController(folder.steps(), folder)
    recorder = Recorder(controller)
    started, reason = controller.run("estimate", lambda p: None)
    assert not started and "missing input" in reason and "capture.txt" in reason

    def broken_job(progress):
        raise ValueError("bad picture")
    assert controller.run("capture", broken_job)[0]
    assert _wait_until(lambda: recorder.ended())
    assert recorder.ended() == [("failed", "capture", "ValueError: bad picture")]
    assert any(e[0] == "log" and "Traceback" in e[2] for e in recorder.events)
    assert controller.states["capture"] == StepState.AVAILABLE and not controller.is_running()


def test_cancel_kills_a_real_external_program(tmp_path):
    folder = FakeSessionFolder(tmp_path)
    controller = WorkflowController(folder.steps(), folder)
    recorder = Recorder(controller)
    script = tmp_path / "slow.py"
    script.write_text("import time\nprint('loading', flush=True)\ntime.sleep(60)\n")
    runner = ExternalToolRunner()
    job = lambda progress: runner.run([sys.executable, str(script)], tmp_path, progress.log)   # noqa: E731
    assert controller.run("capture", job, cancel=runner.cancel)[0]
    assert _wait_until(lambda: any(e[0] == "log" and e[2] == "loading" for e in recorder.events))
    begin = time.monotonic()
    controller.cancel()
    assert _wait_until(lambda: recorder.ended(), seconds=20)
    assert recorder.ended() == [("cancelled", "capture")]
    assert time.monotonic() - begin < 10
    assert controller.states["capture"] == StepState.AVAILABLE


def test_redo_archives_the_later_outputs(tmp_path):
    folder = FakeSessionFolder(tmp_path)
    for step_id in FakeSessionFolder.ORDER:
        _write(folder.output(step_id))
    controller = WorkflowController(folder.steps(), folder)
    assert set(controller.states.values()) == {StepState.COMPLETED}
    assert controller.redo("capture") == (True, "")
    assert folder.archived_after == ["capture"]
    assert controller.states == {"capture": StepState.COMPLETED, "estimate": StepState.AVAILABLE,
                                 "align": StepState.LOCKED}
    assert (tmp_path / "_discarded" / "align.txt").exists()
