"""
session_folder.py – one pose calibration session on disk (pipeline_plan.md section F):

    pose_calibration_sessions/<session_id>/
        session.json                 block 1: what was captured (per camera: config snapshot, timestamp, fingerprint)
        frames/<camera_id>.png       block 1: the raw frame as stored by the app (after the flip), lossless
        estimate/                    block 2: estimate.json (written last) + <group>.npz / <group>.json
        alignment/                   block 3: picks.json, measurements.json, report.json, merged.ply, rig.json
        _discarded/<time>/           outputs moved away by a redo

A step is done when its last file exists: session.json, estimate/estimate.json, alignment/rig.json.
"""
from __future__ import annotations

import json
import shutil
import time
from datetime import datetime
from pathlib import Path

from shared.camera_settings import APP_FOLDER

SESSIONS_FOLDER = APP_FOLDER / "pose_calibration_sessions"
STEP_ORDER = ("capture", "estimate", "alignment")
SESSION_FILE_NAME = "session.json"


class PoseCalibrationSessionFolder:
    def __init__(self, path: Path):
        self.path = Path(path)

    # ── create / open ──
    @classmethod
    def create(cls, root: Path = SESSIONS_FOLDER) -> "PoseCalibrationSessionFolder":
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        base = datetime.now().strftime("%Y%m%d_%H%M%S")
        path, suffix = root / base, 1
        while path.exists():
            suffix += 1
            path = root / f"{base}_{suffix}"
        path.mkdir()
        return cls(path)

    @classmethod
    def open(cls, path: Path) -> "PoseCalibrationSessionFolder":
        path = Path(path)
        if not path.is_dir():
            raise FileNotFoundError(f"no session folder {path}")
        return cls(path)

    @property
    def session_id(self) -> str:
        return self.path.name

    # ── paths ──
    def session_json_path(self) -> Path:
        return self.path / SESSION_FILE_NAME

    def frames_folder(self) -> Path:
        return self.path / "frames"

    def frame_path(self, camera_id: str) -> Path:
        return self.frames_folder() / f"{camera_id}.png"

    def estimation_folder(self) -> Path:
        return self.path / "estimate"

    def estimation_report_path(self) -> Path:
        return self.estimation_folder() / "estimate.json"

    def alignment_folder(self) -> Path:
        return self.path / "alignment"

    def rig_path(self) -> Path:
        return self.alignment_folder() / "rig.json"

    def picks_path(self) -> Path:
        return self.alignment_folder() / "picks.json"

    def measurements_path(self) -> Path:
        return self.alignment_folder() / "measurements.json"

    def step_marker_path(self, step_id: str) -> Path:
        return {"capture": self.session_json_path(), "estimate": self.estimation_report_path(),
                "alignment": self.rig_path()}[step_id]

    # ── session.json ──
    def read_session_json(self) -> dict:
        path = self.session_json_path()
        if not path.is_file():
            return {"session_id": self.session_id, "cameras": {}}
        return json.loads(path.read_text(encoding="utf-8"))

    def write_camera_captures(self, captures: dict[str, dict]) -> None:
        """Adds or replaces the entries of these cameras (a retake of one camera keeps the others)."""
        session = self.read_session_json()
        session["session_id"] = self.session_id
        session.setdefault("created", datetime.now().isoformat(timespec="seconds"))
        session["updated"] = datetime.now().isoformat(timespec="seconds")
        session.setdefault("cameras", {}).update(captures)
        temporary = self.session_json_path().with_suffix(".json.tmp")
        temporary.write_text(json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.session_json_path())

    def captured_camera_ids(self) -> list[str]:
        return [camera_id for camera_id in self.read_session_json().get("cameras", {})
                if self.frame_path(camera_id).is_file()]

    # ── StepFolder ──
    def completed_steps(self) -> list[str]:
        return [step for step in STEP_ORDER if self.step_marker_path(step).exists()]

    def archive_outputs_after(self, step_id: str) -> None:
        """Moves the outputs of the steps AFTER step_id to _discarded/<time>/ (nothing is deleted)."""
        later = STEP_ORDER[STEP_ORDER.index(step_id) + 1:]
        folders = {"estimate": self.estimation_folder(), "alignment": self.alignment_folder()}
        to_move = [folders[step] for step in later if folders[step].exists()]
        if not to_move:
            return
        target = self.path / "_discarded" / time.strftime("%Y%m%d_%H%M%S")
        target.mkdir(parents=True, exist_ok=True)
        for folder in to_move:
            shutil.move(str(folder), str(target / folder.name))
