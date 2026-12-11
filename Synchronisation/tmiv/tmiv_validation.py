"""tmiv_validation.py – block 5 validation (4.6): leave-one-out renders, advisory.

For each exported camera: TmivRenderer rebuilds its view from the OTHER cameras (uncompressed export
files, no encoding), then the render is compared with the camera's own texture:
- masked: only where the camera's own depth is valid (drops the timestamp box, lens borders, the
  static mask);
- exposure-normalised: one gain + offset fitted render → real (cameras expose differently);
- luma PSNR and SSIM, plus an image (real / render / difference) per camera.
Files go to tmiv_export/validation/ (the export's own sequences/T01.json is not touched).
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import cv2
import numpy as np

from shared.external_tool_runner import ExternalToolRunner
from tmiv.tmiv_export import CONTENT_ID, TmivExportFolder
from tmiv.tmiv_synthetic_test import RENDER_CONFIG, read_luma
from tmiv.tmiv_tools import TmivToolPaths

IMAGE_WIDTH = 1280


def exposure_normalise(rendered: np.ndarray, real: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """rendered mapped onto real's brightness: least-squares gain + offset over the mask."""
    gain, offset = np.polyfit(rendered[mask].astype(np.float64), real[mask].astype(np.float64), 1)
    return np.clip(gain * rendered.astype(np.float64) + offset, 0, 255)


def masked_psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    error = np.mean((a[mask].astype(np.float64) - b[mask].astype(np.float64)) ** 2)
    return float(10 * np.log10(255 ** 2 / max(error, 1e-9)))


def masked_ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Mean SSIM (Gaussian 11×11, σ 1.5, the usual constants) over the mask."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b, cov = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2, blur(a * b) - mu_a * mu_b
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return float(ssim[mask].mean())


def comparison_image(real: np.ndarray, rendered: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Real on top, render in the middle, |difference| ×3 below (masked-out areas blue)."""
    difference = cv2.cvtColor(np.clip(3.0 * np.abs(real.astype(np.float64) - rendered), 0, 255).astype(np.uint8),
                              cv2.COLOR_GRAY2BGR)
    difference[~mask] = (120, 40, 0)
    grey = lambda x: cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    image = np.vstack([grey(real), grey(rendered), difference])
    if image.shape[1] > IMAGE_WIDTH:
        scale = IMAGE_WIDTH / image.shape[1]
        image = cv2.resize(image, (IMAGE_WIDTH, int(round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    return image


def sequence_without(sequence: dict, target: str) -> dict:
    """All cameras stay (the renderer needs the target's parameters); only the sources change."""
    result = copy.deepcopy(sequence)
    result["sourceCameraNames"] = [c["Name"] for c in sequence["cameras"] if c["Name"] != target]
    result["sourceCameraIds"] = list(range(len(result["sourceCameraNames"])))
    return result


class TmivValidation:
    def __init__(self, folder: TmivExportFolder, tools: TmivToolPaths, runner: ExternalToolRunner | None = None):
        self.folder, self.tools, self.runner = folder, tools, runner or ExternalToolRunner()
        self.export = folder.load_export()
        if not self.export:
            raise RuntimeError("no complete export (export.json missing): run the export first")
        self.sequence = json.loads(folder.sequence_path().read_text(encoding="utf-8"))
        self.out = folder.path / "validation"

    def cancel(self) -> None:
        self.runner.cancel()

    def render_config(self, target: str) -> dict:
        config = copy.deepcopy(RENDER_CONFIG)
        config["inputSequenceConfigPathFmt"] = f"validation/{{1}}_without_{target}.json"
        config["inputViewportParamsPathFmt"] = f"validation/{{1}}_without_{target}.json"
        config["outputViewportTexturePathFmt"] = "validation/{1}_{4}_tex_{5}x{6}_{7}.yuv"
        return config

    def render(self, target: str, frame: int) -> tuple[Path, list[str]]:
        self.out.mkdir(parents=True, exist_ok=True)
        self.folder.write_json(self.out / f"{CONTENT_ID}_without_{target}.json", sequence_without(self.sequence, target))
        config_path = self.out / f"render_{target}.json"
        self.folder.write_json(config_path, self.render_config(target))
        for old in self.out.glob(f"{CONTENT_ID}_{target}_tex_*.yuv"):
            old.unlink()
        lines: list[str] = []
        code = self.runner.run([str(self.tools.renderer), "-c", str(config_path),
                                "-p", "inputDirectory", str(self.folder.path),
                                "-p", "outputDirectory", str(self.folder.path),
                                "-p", "configDirectory", str(self.folder.path),
                                "-s", CONTENT_ID, "-n", "1", "-N", "1", "-f", str(frame), "-r", "R0", "-v", target],
                               working_folder=self.folder.path, on_output_line=lines.append)
        outputs = list(self.out.glob(f"{CONTENT_ID}_{target}_tex_*.yuv"))
        if code != 0 or len(outputs) != 1:
            raise RuntimeError(f"TmivRenderer failed for {target} (exit {code}): {' | '.join(lines[-3:])[:300]}")
        return outputs[0], lines

    def leave_one_out(self, target: str, frame: int) -> dict:
        started = time.time()
        camera = next(c for c in self.sequence["cameras"] if c["Name"] == target)
        width, height = camera["Resolution"]
        render_path, _ = self.render(target, frame)
        rendered = read_luma(render_path, width, height)
        pixels = width * height
        real = np.fromfile(str(self.folder.texture_path(target, width, height)), np.uint8, count=pixels,
                           offset=frame * pixels * 3 // 2).reshape(height, width)
        levels = np.fromfile(str(self.folder.depth_path(target, width, height)), "<u2", count=pixels,
                             offset=frame * pixels * 3).reshape(height, width)
        mask = levels > 0
        normalised = exposure_normalise(rendered, real, mask)
        result = {"camera": target, "frame": frame, "sources": len(self.sequence["cameras"]) - 1,
                  "psnr_db": round(masked_psnr(normalised, real, mask), 2),
                  "psnr_raw_db": round(masked_psnr(rendered, real, mask), 2),
                  "ssim": round(masked_ssim(normalised, real, mask), 4),
                  "masked_out": round(float(1 - mask.mean()), 4), "seconds": round(time.time() - started, 1)}
        image = comparison_image(real, normalised, mask)
        cv2.imencode(".jpg", image)[1].tofile(str(self.out / f"leave_one_out_{target}.jpg"))
        return result

    def run_all(self, progress, frame: int | None = None, cameras: list[str] | None = None) -> dict:
        frame = self.export["frames"] // 2 if frame is None else frame
        cameras = cameras or [c["Name"] for c in self.sequence["cameras"]]
        results = []
        for n, target in enumerate(cameras):
            progress(int(100 * n / len(cameras)), f"rendering {target} from the others")
            results.append(self.leave_one_out(target, frame))
        report = {"frame": frame, "encoded": False, "results": results}
        self.folder.write_json(self.out / "validation.json", report)
        progress(100, "validation written")
        return report
