"""
workflow_controller.py – the ordered steps of a window and their state, worked out from FILES
only (design rule 1, "folders are the contract"):

    LOCKED     a required input file is missing (never because of a warning, rule 4)
    RUNNING    the step running now
    STALE      all outputs exist, but an input file is newer than the oldest output
               (e.g. Capture was redone after Estimate ran)
    COMPLETED  all outputs exist
    AVAILABLE  otherwise (a step with no listed outputs is never "completed")

A cancelled or failed step that wrote only part of its outputs is therefore not completed;
the partial files are left in place for inspection.

`compute_step_states` is plain Python (testable without Qt); `WorkflowController` adds the
background thread (StepRunnerThread), one step at a time, cancel and redo.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable

from PyQt5.QtCore import QObject, pyqtSignal

from shared.progress import ProgressReporter
from shared.step_folder import StepFolder
from workflow.step_runner_thread import StepRunnerThread


class StepState(Enum):
    LOCKED = "locked"
    AVAILABLE = "available"
    RUNNING = "running"
    COMPLETED = "completed"
    STALE = "stale"


@dataclass
class WorkflowStep:
    step_id: str
    title: str
    required_inputs: Callable[[], list[Path]]      # files that must exist before the step can run
    produced_outputs: Callable[[], list[Path]]     # files the step writes; all present = completed


def missing_inputs(step: WorkflowStep) -> list[Path]:
    return [Path(path) for path in step.required_inputs() if not Path(path).exists()]


def compute_step_state(step: WorkflowStep, running_step_id: str | None = None) -> StepState:
    if step.step_id == running_step_id:
        return StepState.RUNNING
    if missing_inputs(step):
        return StepState.LOCKED
    outputs = [Path(path) for path in step.produced_outputs()]
    if not outputs or not all(path.exists() for path in outputs):
        return StepState.AVAILABLE
    inputs = [Path(path) for path in step.required_inputs()]
    if inputs and max(p.stat().st_mtime for p in inputs) > min(p.stat().st_mtime for p in outputs):
        return StepState.STALE
    return StepState.COMPLETED


def compute_step_states(steps: list[WorkflowStep], running_step_id: str | None = None) -> dict[str, StepState]:
    return {step.step_id: compute_step_state(step, running_step_id) for step in steps}


class WorkflowController(QObject):
    states_changed = pyqtSignal(dict)            # {step_id: StepState}
    step_progress = pyqtSignal(str, int, str)    # step_id, pct, message
    step_log = pyqtSignal(str, str)              # step_id, one output line
    step_finished = pyqtSignal(str, object)      # step_id, the job's result
    step_failed = pyqtSignal(str, str)           # step_id, message
    step_cancelled = pyqtSignal(str)             # step_id

    def __init__(self, steps: list[WorkflowStep], folder: StepFolder, parent=None):
        super().__init__(parent)
        ids = [step.step_id for step in steps]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate step ids: {ids}")
        self.steps = list(steps)
        self.folder = folder
        self.running_step_id: str | None = None
        self._thread: StepRunnerThread | None = None
        self._cancel_function: Callable[[], None] | None = None
        self._cancel_requested = False
        self.states: dict[str, StepState] = {}
        self.refresh_states()

    def step(self, step_id: str) -> WorkflowStep:
        for step in self.steps:
            if step.step_id == step_id:
                return step
        raise KeyError(step_id)

    def refresh_states(self) -> dict[str, StepState]:
        self.states = compute_step_states(self.steps, self.running_step_id)
        self.states_changed.emit(dict(self.states))
        return self.states

    def is_running(self) -> bool:
        return self.running_step_id is not None

    def run(self, step_id: str, job: Callable[[ProgressReporter], object],
            cancel: Callable[[], None] | None = None) -> tuple[bool, str]:
        """Starts `job` in the background. Returns (started, reason). `cancel` is called by
        cancel(), e.g. ExternalToolRunner.cancel to kill a model."""
        step = self.step(step_id)
        if self.is_running():
            return False, f"'{self.step(self.running_step_id).title}' is still running"
        missing = missing_inputs(step)
        if missing:
            return False, "missing input: " + ", ".join(str(path) for path in missing)
        self.running_step_id = step_id
        self._cancel_function = cancel
        self._cancel_requested = False
        thread = StepRunnerThread(job, self)
        thread.progress.connect(lambda pct, msg: self.step_progress.emit(step_id, pct, msg))
        thread.log_line.connect(lambda line: self.step_log.emit(step_id, line))
        thread.finished_with.connect(lambda result: self._on_job_ended(step_id, result, None))
        thread.failed.connect(lambda message: self._on_job_ended(step_id, None, message))
        self._thread = thread
        thread.start()
        self.refresh_states()
        return True, ""

    def cancel(self) -> None:
        """Asks the running step to stop (no-op when nothing runs). The step ends with
        step_cancelled once its job has returned."""
        if not self.is_running() or self._cancel_requested:
            return
        self._cancel_requested = True
        if self._cancel_function is not None:
            self._cancel_function()

    def redo(self, step_id: str) -> tuple[bool, str]:
        """Prepares a step to be run again: the outputs of the LATER steps are moved to
        _discarded/ (they depend on this one). This step's own outputs are overwritten by the run."""
        self.step(step_id)
        if self.is_running():
            return False, "a step is running"
        self.folder.archive_outputs_after(step_id)
        self.refresh_states()
        return True, ""

    def wait(self, timeout_ms: int = 30000) -> bool:
        """Blocks until the running job's thread ends (for closing a window, and tests)."""
        return self._thread.wait(timeout_ms) if self._thread is not None else True

    def _on_job_ended(self, step_id: str, result, failure: str | None) -> None:
        cancelled = self._cancel_requested
        if self._thread is not None:
            self._thread.wait()
            self._thread.deleteLater()
        self._thread = None
        self.running_step_id = None
        self._cancel_function = None
        self._cancel_requested = False
        self.refresh_states()
        if cancelled:
            self.step_cancelled.emit(step_id)
        elif failure is not None:
            self.step_failed.emit(step_id, failure)
        else:
            self.step_finished.emit(step_id, result)
