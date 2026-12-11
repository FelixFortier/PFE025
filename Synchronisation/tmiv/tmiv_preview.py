"""Moving-camera preview: a virtual camera glides between two real cameras through the exported scene.

TmivRenderer renders it straight from the export (colour + depth videos, no encoding), so it shows
what a viewer would see minus compression losses. The path is a TMIV pose trace (CSV: position
offset from the viewport camera, absolute yaw/pitch/roll in degrees, one row per output frame).
Several renderer processes run at once, each on its own slice of frames; the result is an MP4.
"""
from __future__ import annotations

import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from tmiv.tmiv_export import CONTENT_ID, TmivExportFolder
from tmiv.tmiv_synthetic_test import RENDER_CONFIG
from tmiv.tmiv_tools import TmivToolPaths
from shared.external_tool_runner import ExternalToolRunner

PREVIEW_SIZE = (960, 540)
TRACE = "glide"


def smoothstep(t: np.ndarray) -> np.ndarray:
    """0→1 with zero speed at both ends (the camera eases in and out)."""
    return t * t * (3 - 2 * t)


def glide_trace(start: dict, end: dict, frames: int) -> np.ndarray:
    """Rows of X, Y, Z (offset from start's position), yaw, pitch, roll for a glide start → end."""
    t = smoothstep(np.linspace(0.0, 1.0, frames))[:, None]
    p0, p1 = np.asarray(start["Position"], float), np.asarray(end["Position"], float)
    r0, r1 = np.asarray(start["Rotation"], float), np.asarray(end["Rotation"], float)
    turn = (r1 - r0 + 180.0) % 360.0 - 180.0             # shortest way round (yaw 170 → -170 is 20°)
    return np.hstack([t * (p1 - p0), r0 + t * turn])


def viewport_camera(start: dict, size: tuple[int, int] = PREVIEW_SIZE) -> dict:
    """A perspective camera at `start`, same field of view as a 90° lens if start is a 360° camera."""
    width, height = size
    if start.get("Projection") == "Perspective":
        focal = start["Focal"][0] * width / start["Resolution"][0]
    else:
        focal = width / 2.0                               # 90° horizontal field of view
    camera = {k: v for k, v in start.items() if k not in ("Hor_range", "Ver_range")}
    camera.update({"Name": "viewport", "Resolution": [width, height], "Projection": "Perspective",
                   "Focal": [focal, focal], "Principle_point": [(width - 1) / 2.0, (height - 1) / 2.0]})
    return camera


def write_trace(path: Path, rows: np.ndarray) -> None:
    lines = ["X,Y,Z,Yaw,Pitch,Roll"] + [",".join(f"{v:.6f}" for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def yuv_frames_to_bgr(path: Path, width: int, height: int):
    ten_bit = path.stem.endswith("10le")
    size = width * height * 3 // 2
    data = np.fromfile(str(path), "<u2" if ten_bit else np.uint8)
    if ten_bit:
        data = (data >> 2).astype(np.uint8)
    for index in range(len(data) // size):
        yuv = data[index * size:(index + 1) * size].reshape(height * 3 // 2, width)
        yield cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)


class TmivPreview:
    def __init__(self, folder: TmivExportFolder, tools: TmivToolPaths):
        self.folder, self.tools = folder, tools
        self.sequence = json.loads(folder.sequence_path().read_text(encoding="utf-8"))
        self.out = folder.path / "preview"

    def camera(self, name: str) -> dict:
        return next(c for c in self.sequence["cameras"] if c["Name"] == name)

    def run(self, progress, start: str, end: str, frames: int = 60, first_frame: int = 0,
            workers: int = 12) -> Path:
        started = time.time()
        self.out.mkdir(parents=True, exist_ok=True)
        for old in self.out.glob("*"):
            old.unlink()
        frames = min(frames, self.sequence["Frames_number"] - first_frame)
        viewport = viewport_camera(self.camera(start))
        sequence = copy.deepcopy(self.sequence)
        sequence["cameras"].append(viewport)
        self.folder.write_json(self.out / f"{CONTENT_ID}_viewport.json", sequence)
        config = copy.deepcopy(RENDER_CONFIG)
        config.update({"inputViewportParamsPathFmt": "preview/{1}_viewport.json",
                       "inputPoseTracePathFmt": "preview/{3}.csv",
                       "outputViewportTexturePathFmt": "preview/{1}_{4}_tex_{5}x{6}_{7}.yuv"})
        config_path = self.out / "render.json"
        self.folder.write_json(config_path, config)

        trace = glide_trace(self.camera(start), self.camera(end), frames)
        slices = [s for s in np.array_split(np.arange(frames), max(1, min(workers, frames))) if len(s)]
        done = [0]

        def render(index: int, rows: np.ndarray) -> Path:
            name = f"{TRACE}{index:02}"
            write_trace(self.out / f"{name}.csv", trace[rows])
            lines: list[str] = []
            code = ExternalToolRunner().run(
                [str(self.tools.renderer), "-c", str(config_path),
                 "-p", "inputDirectory", str(self.folder.path), "-p", "outputDirectory", str(self.folder.path),
                 "-p", "configDirectory", str(self.folder.path),
                 "-s", CONTENT_ID, "-n", str(len(rows)), "-N", str(len(rows)),
                 "-f", str(first_frame + int(rows[0])), "-r", "R0", "-P", name],
                working_folder=self.folder.path, on_output_line=lines.append)
            outputs = list(self.out.glob(f"{CONTENT_ID}_{name}_tex_*.yuv"))
            if code != 0 or len(outputs) != 1:
                raise RuntimeError(f"TmivRenderer failed on {name} (exit {code}): {' | '.join(lines[-3:])[:300]}")
            done[0] += 1
            progress(int(100 * done[0] / (len(slices) + 1)), f"part {done[0]}/{len(slices)} rendered")
            return outputs[0]

        progress(1, f"{frames} frames, {start} -> {end}, {len(slices)} renderer(s) at once")
        with ThreadPoolExecutor(len(slices)) as pool:
            parts = list(pool.map(lambda job: render(*job), enumerate(slices)))

        width, height = viewport["Resolution"]
        video = self.out / f"preview_{start}_to_{end}.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), self.sequence["Fps"], (width, height))
        for part in parts:
            for image in yuv_frames_to_bgr(part, width, height):
                writer.write(image)
        writer.release()
        for part in parts:
            part.unlink()
        progress(100, f"preview written in {time.time() - started:.0f} s")
        return video
