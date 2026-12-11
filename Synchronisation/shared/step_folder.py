"""step_folder.py – a folder whose files say which workflow steps are done.

Implemented by PoseCalibrationSessionFolder, DepthFolder and TmivExportFolder (later phases).
"""
from pathlib import Path
from typing import Protocol


class StepFolder(Protocol):
    path: Path

    @classmethod
    def open(cls, path: Path) -> "StepFolder": ...
    def completed_steps(self) -> list[str]: ...
    def archive_outputs_after(self, step_id: str) -> None: ...   # moves the outputs of later steps to _discarded/
