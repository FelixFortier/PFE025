"""
step_runner_thread.py – runs one long step job in a background thread (the only Qt part of
running a step). The job is a plain function `job(progress) -> result`; `progress` is a
ProgressReporter whose calls become Qt signals, so the window can update safely.

An exception inside the job never crashes the app: it becomes `failed(message)`, and the
traceback goes to `log_line`.
"""
from __future__ import annotations

import traceback
from typing import Callable

from PyQt5.QtCore import QThread, pyqtSignal

from shared.progress import ProgressReporter


class _SignalProgressReporter:
    """ProgressReporter that forwards to the thread's signals."""

    def __init__(self, thread: "StepRunnerThread"):
        self._thread = thread

    def __call__(self, pct: int, msg: str) -> None:
        self._thread.progress.emit(max(0, min(100, int(pct))), str(msg))

    def log(self, line: str) -> None:
        self._thread.log_line.emit(str(line))


class StepRunnerThread(QThread):
    progress = pyqtSignal(int, str)
    log_line = pyqtSignal(str)
    finished_with = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, job: Callable[[ProgressReporter], object], parent=None):
        super().__init__(parent)
        self._job = job

    def run(self) -> None:
        try:
            result = self._job(_SignalProgressReporter(self))
        except BaseException as error:          # noqa: BLE001 – reported, never raised into Qt
            for line in traceback.format_exc().rstrip().splitlines():
                self.log_line.emit(line)
            self.failed.emit(f"{type(error).__name__}: {error}")
            return
        self.finished_with.emit(result)
