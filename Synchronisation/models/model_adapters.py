"""
model_adapters.py – one adapter per external model: what images it wants, the command that
runs it in its own env, and how to read its output files back. The app and the models
only exchange FILES (PNG in, .npy/.npz out; never pickles).

| adapter                    | program (cwd = repo root)                        | input            | output                         |
|----------------------------|--------------------------------------------------|------------------|--------------------------------|
| PanoVGGTAdapter            | python -m panovggt_api                           | 1036×518 ERP     | poses c2w + radial depth       |
| VGGTAdapter                | <repo>/tools/run_vggt.py                         | Ottica 518×294   | poses (w2c → c2w) + planar     |
| DepthAnyPanoramasAdapter   | PFE025/model_runners/run_dap.py                  | 1024×512 ERP     | metres = 100·raw, radial       |
| VideoDepthAnythingAdapter  | PFE025/model_runners/run_video_depth_anything.py | full 1280×720    | metres, planar (whole clip)    |

`run_model(adapter, runner, ...)` writes the inputs, runs, and reads the outputs; the
runners' "WARNING: peak reserved GPU memory …" line (Windows hides an out-of-memory as a
12–25× slowdown) ends up in the result's warnings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from models.model_environment import ModelEnvironmentSettings
from shared.camera_settings import APP_FOLDER
from shared.external_tool_runner import ExternalToolRunner
from shared.image_preparation import FULL_RESOLUTION, PreparationTarget, PreparedImage

MODEL_RUNNERS_FOLDER = APP_FOLDER.parent / "model_runners"
# printed by run_dap.py / run_video_depth_anything.py; other "WARNING" lines (xformers, Triton…) are noise
GPU_MEMORY_WARNING_MARKER = "WARNING: peak reserved GPU memory"


@dataclass
class SceneReconstructionResult:
    image_names: list[str]
    camera_to_world: np.ndarray                 # (S, 4, 4) model units, OpenCV camera axes
    depth: np.ndarray                           # (S, H, W) float32 (radial: PanoVGGT; planar: VGGT)
    confidence: np.ndarray | None               # (S, H, W) VGGT only
    intrinsics_model: np.ndarray | None         # (S, 3, 3) model pixels, pixel-centre convention (VGGT only)
    warnings: list[str] = field(default_factory=list)


@dataclass
class DepthPrediction:
    frame_names: list[str]
    depth_metres: np.ndarray                    # (S, H, W) float32, before the scale fit; NaN where non-finite
    depth_kind: str                             # "radial" | "planar"
    output_type: str
    warnings: list[str] = field(default_factory=list)


class ModelRunError(RuntimeError):
    """The program failed (non-zero exit) or its output files are missing."""


class ModelRunCancelled(RuntimeError):
    pass


class ModelAdapter:
    output_type: str = ""            # "metric_depth" | "pose_and_depth"
    depth_kind: str = ""             # "radial" | "planar"
    is_video_model: bool = False     # True: one call for the whole clip, frames in name order

    def __init__(self, environment: ModelEnvironmentSettings):
        self.environment = environment

    def preparation_target(self) -> PreparationTarget:
        raise NotImplementedError

    def required_files(self) -> list[Path]:
        """Files the run needs besides python/repo/checkpoint (for check_model_environment)."""
        return []

    def write_inputs(self, images: list[PreparedImage], names: list[str], input_folder: Path) -> None:
        """One PNG per image, `<name>.png`, in an input folder that holds no other PNG (the
        programs read every PNG of the folder)."""
        input_folder = Path(input_folder)
        input_folder.mkdir(parents=True, exist_ok=True)
        if len(images) != len(names) or len(set(names)) != len(names):
            raise ValueError("one unique name per image is needed")
        leftovers = sorted(set(p.stem for p in input_folder.glob("*.png")) - set(names))
        if leftovers:
            raise ValueError(f"{input_folder} already holds other PNGs ({leftovers[:3]}…): use an empty folder")
        for image, name in zip(images, names):
            self.write_input(image, name, input_folder)

    @staticmethod
    def write_input(image: PreparedImage, name: str, input_folder: Path) -> None:
        """One PNG, `<name>.png` (long clips: written one by one, so the frames are never all in memory;
        the caller keeps the folder free of other PNGs)."""
        ok, encoded = cv2.imencode(".png", image.image_bgr)
        if not ok:
            raise ValueError(f"could not encode {name}")
        encoded.tofile(str(Path(input_folder) / f"{name}.png"))

    def build_command(self, input_folder: Path, output_folder: Path) -> list[str]:
        raise NotImplementedError

    def working_folder(self) -> Path:
        return self.environment.repository_folder      # VDA (./checkpoints) and DAP (DINOv3 path) need it

    def read_outputs(self, output_folder: Path, names: list[str]):
        raise NotImplementedError


# ── scene reconstruction (pose calibration, block 2) ─────────────────────────

class PanoVGGTAdapter(ModelAdapter):
    output_type = "pose_and_depth"
    depth_kind = "radial"
    MODEL_INPUT_SIZE = (1036, 518)

    def preparation_target(self) -> PreparationTarget:
        return PreparationTarget("model_input", self.MODEL_INPUT_SIZE, crop_to_aspect=False,
                                 stretch_eye_to_2_1=True, resize_method="area")

    def required_files(self) -> list[Path]:
        return [self.environment.repository_folder / "panovggt_api" / "__main__.py"]

    def build_command(self, input_folder: Path, output_folder: Path) -> list[str]:
        width, height = self.MODEL_INPUT_SIZE
        return self.environment.command_prefix() + [
            "-m", "panovggt_api", "--checkpoint", str(self.environment.checkpoint_path),
            "--input", str(Path(input_folder).resolve()), "--output", str(Path(output_folder).resolve()),
            "--resolution", str(height), str(width), "--no-ply"]

    def read_outputs(self, output_folder: Path, names: list[str]) -> SceneReconstructionResult:
        # panovggt_api writes <output>/<input folder name>/result.npz; there is one sequence per run
        results = sorted(Path(output_folder).glob("*/result.npz"))
        if len(results) != 1:
            raise ModelRunError(f"expected one result.npz under {output_folder}, found {len(results)}")
        with np.load(results[0], allow_pickle=False) as data:
            order = _order_by_names([Path(str(n)).stem for n in data["names"]], names)
            depth = np.asarray(data["depth"], np.float32)
            if depth.ndim == 4:                      # (S, H, W, 1) in some versions: squeeze
                depth = depth[..., 0]
            return SceneReconstructionResult(
                image_names=list(names), camera_to_world=np.asarray(data["camera_poses"], np.float64)[order],
                depth=depth[order], confidence=None, intrinsics_model=None)


class VGGTAdapter(ModelAdapter):
    """VGGT on the Otticas (one group). The world is the camera of the FIRST image in name order.

    Intrinsics: VGGT predicts only the focal; its principal point is the image centre (w/2, h/2),
    which is already the pixel-centre convention, so no +0.5 is added (the full-resolution
    principal point then lands on W/2, H/2 as pipeline_plan.md block 2 step 5 requires).
    """
    output_type = "pose_and_depth"
    depth_kind = "planar"
    MODEL_INPUT_SIZE = (518, 294)            # 1280×720 cropped to 1268×720 (symmetric), then resized

    def preparation_target(self) -> PreparationTarget:
        return PreparationTarget("model_input", self.MODEL_INPUT_SIZE, crop_to_aspect=True,
                                 stretch_eye_to_2_1=False, resize_method="area")

    def _script(self) -> Path:
        return self.environment.repository_folder / "tools" / "run_vggt.py"

    def required_files(self) -> list[Path]:
        return [self._script()]

    def build_command(self, input_folder: Path, output_folder: Path) -> list[str]:
        return self.environment.command_prefix() + [str(self._script()), str(Path(input_folder).resolve()),
                                                    str(Path(output_folder).resolve())]

    def read_outputs(self, output_folder: Path, names: list[str]) -> SceneReconstructionResult:
        path = Path(output_folder) / "prediction.npz"
        if not path.is_file():
            raise ModelRunError(f"missing {path}")
        with np.load(path, allow_pickle=False) as data:
            order = _order_by_names([Path(str(n)).stem for n in data["names"]], names)
            world_to_camera = np.asarray(data["extrinsic"], np.float64)          # (S, 3, 4)
            return SceneReconstructionResult(
                image_names=list(names), camera_to_world=invert_world_to_camera(world_to_camera)[order],
                depth=np.asarray(data["depth"], np.float32)[order],
                confidence=np.asarray(data["depth_conf"], np.float32)[order],
                intrinsics_model=np.asarray(data["intrinsic_model_pixels"], np.float64)[order])


# ── depth (block 4) ──────────────────────────────────────────────────────────

class DepthAnyPanoramasAdapter(ModelAdapter):
    output_type = "metric_depth"
    depth_kind = "radial"
    is_video_model = False
    METRES_PER_RAW = 100.0
    MODEL_INPUT_SIZE = (1024, 512)

    def preparation_target(self) -> PreparationTarget:
        return PreparationTarget("model_input", self.MODEL_INPUT_SIZE, crop_to_aspect=False,
                                 stretch_eye_to_2_1=True, resize_method="cubic")   # the tested path

    def _script(self) -> Path:
        return MODEL_RUNNERS_FOLDER / "run_dap.py"

    def required_files(self) -> list[Path]:
        return [self._script()]

    def build_command(self, input_folder: Path, output_folder: Path) -> list[str]:
        return self.environment.command_prefix() + [
            str(self._script()), "--frames-dir", str(Path(input_folder).resolve()),
            "--output-dir", str(Path(output_folder).resolve()), "--checkpoint", str(self.environment.checkpoint_path),
            "--input-height", str(self.MODEL_INPUT_SIZE[1]), "--fp16"]

    def read_outputs(self, output_folder: Path, names: list[str]) -> DepthPrediction:
        depths = []
        for name in names:
            path = Path(output_folder) / f"{name}_dap_raw.npy"
            if not path.is_file():
                raise ModelRunError(f"missing {path}")
            depths.append(np.load(path, allow_pickle=False).astype(np.float32) * self.METRES_PER_RAW)
        return DepthPrediction(list(names), _nan_where_not_finite(np.stack(depths)), self.depth_kind, self.output_type)


class VideoDepthAnythingAdapter(ModelAdapter):
    """Metric Video Depth Anything, vitl / fp16 / input_size 392 (the only vitl config that fits
    16 GB). The model resizes internally and returns depth at the input size, so the Ottica
    frames go in uncropped (full resolution, undistorted if the camera has a lens profile)."""
    output_type = "metric_depth"
    depth_kind = "planar"
    is_video_model = True
    ENCODER = "vitl"
    INPUT_SIZE = 392
    OUTPUT_FILE_NAME = "depths.npz"

    def preparation_target(self) -> PreparationTarget:
        return FULL_RESOLUTION

    def _script(self) -> Path:
        return MODEL_RUNNERS_FOLDER / "run_video_depth_anything.py"

    def required_files(self) -> list[Path]:
        return [self._script()]

    def write_inputs(self, images: list[PreparedImage], names: list[str], input_folder: Path) -> None:
        if list(names) != sorted(names):
            raise ValueError("Video Depth Anything reads the frames in name order: give names that sort in time "
                             "order (e.g. zero-padded frame numbers)")
        super().write_inputs(images, names, input_folder)

    def build_command(self, input_folder: Path, output_folder: Path) -> list[str]:
        return self.environment.command_prefix() + [
            str(self._script()), "--frames-dir", str(Path(input_folder).resolve()),
            "--output", str(Path(output_folder).resolve() / self.OUTPUT_FILE_NAME),
            "--checkpoint", str(self.environment.checkpoint_path), "--encoder", self.ENCODER,
            "--input-size", str(self.INPUT_SIZE), "--fp16"]

    def read_outputs(self, output_folder: Path, names: list[str]) -> DepthPrediction:
        path = Path(output_folder) / self.OUTPUT_FILE_NAME
        if not path.is_file():
            raise ModelRunError(f"missing {path}")
        with np.load(path, allow_pickle=False) as data:
            depths = np.asarray(data["depths"], np.float32)
        if len(depths) != len(names):
            raise ModelRunError(f"{len(depths)} depth maps for {len(names)} frames")
        order = np.argsort(np.argsort(names))         # the runner read the PNGs sorted by name
        return DepthPrediction(list(names), _nan_where_not_finite(depths[order]), self.depth_kind, self.output_type)


ADAPTERS = {"panovggt": PanoVGGTAdapter, "vggt": VGGTAdapter, "dap": DepthAnyPanoramasAdapter,
            "video_depth_anything": VideoDepthAnythingAdapter}


# ── running ──────────────────────────────────────────────────────────────────

def run_model(adapter: ModelAdapter, runner: ExternalToolRunner, images: list[PreparedImage], names: list[str],
              input_folder: Path, output_folder: Path,
              on_output_line: Callable[[str], None] | None = None):
    """write_inputs → run → read_outputs. Raises ModelRunCancelled / ModelRunError."""
    adapter.write_inputs(images, names, input_folder)
    return run_model_on_folder(adapter, runner, names, input_folder, output_folder, on_output_line)


def run_model_on_folder(adapter: ModelAdapter, runner: ExternalToolRunner, names: list[str], input_folder: Path,
                        output_folder: Path, on_output_line: Callable[[str], None] | None = None):
    """run → read_outputs, on an input folder already holding `<name>.png` for every name."""
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    last_lines: list[str] = []
    warnings: list[str] = []

    def collect(line: str):
        last_lines.append(line)
        del last_lines[:-20]
        if GPU_MEMORY_WARNING_MARKER in line:
            warnings.append(line.strip())
        if on_output_line is not None:
            on_output_line(line)

    exit_code = runner.run(adapter.build_command(input_folder, output_folder), adapter.working_folder(), collect,
                           adapter.environment.extra_environment())
    if runner.was_cancelled:
        raise ModelRunCancelled(f"{adapter.environment.model_name} cancelled")
    if exit_code != 0:
        raise ModelRunError(f"{adapter.environment.model_name} exited with code {exit_code}:\n" + "\n".join(last_lines))
    result = adapter.read_outputs(output_folder, names)
    result.warnings.extend(warnings)
    return result


def invert_world_to_camera(world_to_camera: np.ndarray) -> np.ndarray:
    """(S, 3, 4) [R | t] world→camera → (S, 4, 4) camera→world."""
    rotation, translation = world_to_camera[:, :, :3], world_to_camera[:, :, 3]
    camera_to_world = np.tile(np.eye(4), (len(world_to_camera), 1, 1))
    camera_to_world[:, :3, :3] = np.transpose(rotation, (0, 2, 1))
    camera_to_world[:, :3, 3] = -np.einsum("sji,sj->si", rotation, translation)
    return camera_to_world


def _order_by_names(output_names: list[str], wanted: list[str]) -> np.ndarray:
    missing = [name for name in wanted if name not in output_names]
    if missing:
        raise ModelRunError(f"output has no result for {missing}")
    return np.array([output_names.index(name) for name in wanted])


def _nan_where_not_finite(depth: np.ndarray) -> np.ndarray:
    depth = depth.astype(np.float32, copy=True)
    depth[~np.isfinite(depth)] = np.nan
    return depth
