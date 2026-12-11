"""
external_tool_runner.py – runs one external program (a model in its own Python env, a TMIV
tool) and streams its output line by line. Used by every model adapter and the TMIV pipeline.

* the command is a list of arguments (absolute paths with spaces are fine, rule 8);
* stdout and stderr are merged and passed line by line to `on_output_line`;
* the environment gets PYTHONUNBUFFERED=1 (lines arrive as they are printed),
  PYTHONIOENCODING=utf-8 and CUDA_VISIBLE_DEVICES=0, plus `extra_environment`
  (a "PATH" entry there is PREPENDED to the current PATH);
* `cancel()` (from another thread) kills the whole process tree; `run` then returns
  CANCELLED_EXIT_CODE and `was_cancelled` is True.
"""
from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path
from typing import Callable

CANCELLED_EXIT_CODE = -1
BASE_ENVIRONMENT = {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "CUDA_VISIBLE_DEVICES": "0"}


class ExternalToolRunner:
    def __init__(self):
        self._process: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._cancel_requested = False
        self.was_cancelled = False

    def run(self, command: list[str], working_folder: Path,
            on_output_line: Callable[[str], None] | None = None,
            extra_environment: dict[str, str] | None = None) -> int:
        """Runs `command` in `working_folder` until it ends; returns its exit code."""
        environment = dict(os.environ)
        environment.update(BASE_ENVIRONMENT)
        for key, value in (extra_environment or {}).items():
            if key.upper() == "PATH":
                environment["PATH"] = value + os.pathsep + environment.get("PATH", "")
            else:
                environment[key] = value
        self.was_cancelled = False
        with self._lock:
            self._cancel_requested = False
            self._process = subprocess.Popen(
                [str(part) for part in command], cwd=str(working_folder), env=environment,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                encoding="utf-8", errors="replace", bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        process = self._process
        try:
            for line in process.stdout:
                if on_output_line is not None:
                    on_output_line(line.rstrip("\r\n"))
        except BaseException:
            self._kill_tree(process)        # never leave a model running on the GPU behind an error here
            process.wait()
            with self._lock:
                self._process = None
            raise
        exit_code = process.wait()
        with self._lock:
            self._process = None
            if self._cancel_requested:
                self.was_cancelled = True
                return CANCELLED_EXIT_CODE
        return exit_code

    def cancel(self) -> None:
        """Kills the running program and its children (no-op when nothing runs)."""
        with self._lock:
            process = self._process
            self._cancel_requested = process is not None
        if process is not None:
            self._kill_tree(process)

    @staticmethod
    def _kill_tree(process: subprocess.Popen) -> None:
        if process.poll() is not None:
            return
        if os.name == "nt":       # the whole tree: a model may have started helper processes
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if process.poll() is None:
            process.kill()
