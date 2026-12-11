"""depth_folder.py – <recording>/depth/: what block 4 writes (a StepFolder).

Built so far: the rig copy, the camera choices copy, timeline.json (3.1); raw/ (3.2): per camera
the model's depth for every inferred frame, its valid mask, and an info json written LAST (model
record, chunks, input hash: a camera is done when its info json exists). Final depth and
depth_fit.json come with 3.3–3.5.
The rig copy is re-saved from the loaded rig: paths that pointed inside the calibration session
become absolute, so the copy still finds the session's estimate/ and stills.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from depth.recording_timeline import RecordingTimeline
from shared.camera_rig import CameraRig, RigCameraChoices
from shared.image_preparation import ImagePreparationRecord

DEPTH_FOLDER_NAME = "depth"
RIG_COPY_NAME = "calibration_rig.json"
TIMELINE_NAME = "timeline.json"
FIT_REPORT_NAME = "depth_fit.json"
STEP_ORDER = ["timeline", "depth"]


class DepthFolder:
    def __init__(self, recording_folder: Path):
        self.recording_path = Path(recording_folder)
        self.path = self.recording_path / DEPTH_FOLDER_NAME

    @classmethod
    def open(cls, path: Path) -> "DepthFolder":
        """`path`: the recording folder or its depth/ folder."""
        path = Path(path)
        return cls(path.parent if path.name == DEPTH_FOLDER_NAME else path)

    # ── paths ──
    def rig_copy_path(self) -> Path:
        return self.path / RIG_COPY_NAME

    def timeline_path(self) -> Path:
        return self.path / TIMELINE_NAME

    def fit_report_path(self) -> Path:
        return self.path / FIT_REPORT_NAME

    # ── steps ──
    def _step_files(self, step_id: str) -> list[Path]:
        if step_id == "timeline":
            return [self.rig_copy_path(), RigCameraChoices.path_for(self.rig_copy_path()), self.timeline_path()]
        if not self.path.is_dir():
            return []
        kept = {p.name for p in self._step_files("timeline")} | {"_discarded"}
        return [p for p in self.path.iterdir() if p.name not in kept]       # everything block 4 writes later

    def completed_steps(self) -> list[str]:
        markers = {"timeline": self.timeline_path(), "depth": self.fit_report_path()}
        return [step for step in STEP_ORDER if markers[step].exists()]

    def archive_outputs_after(self, step_id: str) -> None:
        """Moves the outputs of the steps AFTER step_id to depth/_discarded/<time>/ (nothing is deleted)."""
        later = STEP_ORDER[STEP_ORDER.index(step_id) + 1:]
        to_move = [p for step in later for p in self._step_files(step) if p.exists()]
        if not to_move:
            return
        target = self.path / "_discarded" / time.strftime("%Y%m%d_%H%M%S")
        target.mkdir(parents=True, exist_ok=True)
        for path in to_move:
            shutil.move(str(path), str(target / path.name))

    # ── rig ──
    def save_rig_copy(self, rig_path: Path) -> None:
        """rig.json → calibration_rig.json (+ rig_camera_choices.json when there is one)."""
        self.path.mkdir(parents=True, exist_ok=True)
        CameraRig.load(rig_path).save(self.rig_copy_path())
        if RigCameraChoices.path_for(rig_path).is_file():
            RigCameraChoices.load(rig_path).save(self.rig_copy_path())

    def load_rig(self) -> CameraRig:
        return CameraRig.load(self.rig_copy_path())

    # ── timeline ──
    def save_timeline(self, timeline: RecordingTimeline) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        timeline.save(self.timeline_path())

    def load_timeline(self) -> RecordingTimeline:
        return RecordingTimeline.load(self.timeline_path())

    # ── raw model depth (3.2) ──
    def raw_folder(self) -> Path:
        return self.path / "raw"

    def work_folder(self, camera_id: str) -> Path:
        """Scratch PNG/output folders of the model calls (deleted after each camera)."""
        return self.path / "_model_work" / camera_id

    def _raw_paths(self, camera_id: str) -> tuple[Path, Path, Path]:
        folder = self.raw_folder()
        return folder / f"{camera_id}.npy", folder / f"{camera_id}_valid.npy", folder / f"{camera_id}.json"

    def raw_depth_writer(self, camera_id: str, shape: tuple[int, int, int]) -> tuple[np.memmap, np.memmap]:
        """(N, H, W) float16 depth + bool valid, written in place (never all in memory). Removes the
        camera's info json first: an interrupted camera is not done."""
        depth_path, valid_path, info_path = self._raw_paths(camera_id)
        self.raw_folder().mkdir(parents=True, exist_ok=True)
        info_path.unlink(missing_ok=True)
        try:
            return (np.lib.format.open_memmap(depth_path, mode="w+", dtype=np.float16, shape=shape),
                    np.lib.format.open_memmap(valid_path, mode="w+", dtype=bool, shape=shape))
        except OSError as error:      # Windows: a file still memory-mapped elsewhere can't be rewritten
            raise RuntimeError(f"{depth_path.name} is still open (a viewer or an earlier result kept in memory?): "
                               f"close it and run again ({error})") from error

    def save_raw_info(self, camera_id: str, info: dict) -> None:
        self._raw_paths(camera_id)[2].write_text(json.dumps(info, indent=2), encoding="utf-8")

    def raw_info(self, camera_id: str) -> dict | None:
        path = self._raw_paths(camera_id)[2]
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def raw_input_hash(self, camera_id: str) -> str | None:
        """None when not done, or when the arrays were deleted after the run (the json is kept)."""
        info = self.raw_info(camera_id)
        depth_path, valid_path, _ = self._raw_paths(camera_id)
        if not info or not depth_path.is_file() or not valid_path.is_file():
            return None
        return info.get("input_hash")

    def delete_raw_arrays(self, camera_id: str) -> None:
        """4.9.1: the raw arrays go once the final depth exists; the small json (grid record) stays."""
        depth_path, valid_path, _ = self._raw_paths(camera_id)
        depth_path.unlink(missing_ok=True)
        valid_path.unlink(missing_ok=True)

    def model_record(self, camera_id: str) -> ImagePreparationRecord:
        """The 4.4 model-grid record (how the raw depth grid maps to the recorded frame)."""
        return ImagePreparationRecord.from_dict(self.raw_info(camera_id)["record"])

    def open_raw(self, camera_id: str) -> tuple[np.ndarray, np.ndarray]:
        depth_path, valid_path, _ = self._raw_paths(camera_id)
        return np.load(depth_path, mmap_mode="r"), np.load(valid_path, mmap_mode="r")

    # ── scale fit (3.3) ──
    def save_fit(self, camera_id: str, fit: dict) -> None:
        """One camera's entry of depth_fit.json (the other cameras are kept)."""
        fits = self.load_fits()
        fits[camera_id] = fit
        self.fit_report_path().write_text(json.dumps(fits, indent=2, default=float), encoding="utf-8")

    def load_fits(self) -> dict:
        path = self.fit_report_path()
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    # ── stabilised depth (3.4) ──
    def _final_paths(self, camera_id: str) -> tuple[Path, Path]:
        return self.path / f"{camera_id}.npy", self.path / f"{camera_id}_valid.npy"

    def final_depth_writer(self, camera_id: str, shape: tuple[int, int, int]) -> tuple[np.memmap, np.memmap]:
        """(S, h, w) float16 metres per tick + bool valid, on the model grid."""
        depth_path, valid_path = self._final_paths(camera_id)
        try:
            return (np.lib.format.open_memmap(depth_path, mode="w+", dtype=np.float16, shape=shape),
                    np.lib.format.open_memmap(valid_path, mode="w+", dtype=bool, shape=shape))
        except OSError as error:
            raise RuntimeError(f"{depth_path.name} is still open elsewhere: close it and run again ({error})") from error

    def open_final(self, camera_id: str) -> tuple[np.ndarray, np.ndarray]:
        depth_path, valid_path = self._final_paths(camera_id)
        return np.load(depth_path, mmap_mode="r"), np.load(valid_path, mmap_mode="r")

    def has_final(self, camera_id: str) -> bool:
        return all(path.is_file() for path in self._final_paths(camera_id))

    def previews_folder(self) -> Path:
        return self.path / "previews"
