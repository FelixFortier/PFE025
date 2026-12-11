"""tmiv_encoding.py – block 5.7: TmivEncoder → vvencFFapp (every texture AND geometry atlas) →
TmivMultiplexer (RPn ≠ RP0) → TmivDecoder rendering one source view (the check).

Same command lines as TMIV's encode.py (tmiv_commands). Every program runs through
ExternalToolRunner (cancel kills it); each one's output goes to a .log next to its output, and
the last lines are kept for the error message. A smoke test = the same chain on the first
SMOKE_FRAMES frames (output folders are named by frame count: A8/… vs A<frames>/…).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from shared.external_tool_runner import ExternalToolRunner
from tmiv.tmiv_commands import (component_of, decoder_command, encoder_command, multiplexer_command,
                                read_vsb_info, vvenc_command)
from tmiv.tmiv_export import CONTENT_ID, TmivExportFolder, read_qp_file
from tmiv.tmiv_tools import TmivToolPaths

SMOKE_FRAMES = 8
DEFAULT_RATE = "RP1"


class TmivEncodingError(RuntimeError):
    pass


@dataclass
class EncodingResult:
    frames: int
    rate_id: str
    bitstream: Path
    bitstream_bytes: int
    kbps: float
    atlases: list[dict]
    seconds: dict[str, float]
    check_view: str | None = None
    check_psnr_db: float | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["bitstream"] = str(self.bitstream)
        return d


class TmivEncodingPipeline:
    def __init__(self, folder: TmivExportFolder, tools: TmivToolPaths, runner: ExternalToolRunner | None = None,
                 threads: int = 8):
        self.folder, self.tools, self.runner, self.threads = folder, tools, runner or ExternalToolRunner(), threads
        self.export = folder.load_export()
        if not self.export:
            raise TmivEncodingError("no complete export (export.json missing): run the export first")
        self.encode_config = json.loads(folder.config_path("encode").read_text(encoding="utf-8"))
        self.mux_config = json.loads(folder.config_path("mux").read_text(encoding="utf-8"))
        self.decode_config = json.loads(folder.config_path("decode").read_text(encoding="utf-8"))

    def cancel(self) -> None:
        self.runner.cancel()

    def _run(self, name: str, command: list[str], log_path: Path, progress) -> list[str]:
        """Runs one program; its output → log file + progress.log. Raises on failure or cancel."""
        log_path.parent.mkdir(parents=True, exist_ok=True)
        tail: list[str] = []
        with open(log_path, "w", encoding="utf-8") as log:
            log.write(" ".join(command) + "\n")

            def on_line(line):
                log.write(line + "\n")
                tail.append(line)
                del tail[:-20]
                progress.log(line)
            code = self.runner.run(command, working_folder=self.folder.path, on_output_line=on_line)
        if getattr(self.runner, "was_cancelled", False):
            from models.model_adapters import ModelRunCancelled
            raise ModelRunCancelled(f"{name} cancelled")
        if code != 0:
            errors = [l for l in tail if "error" in l.lower()] or tail[-3:]
            raise TmivEncodingError(f"{name} failed (exit {code}): {' | '.join(errors)[:400]} — log: {log_path}")
        return tail

    def run_smoke_test(self, progress, check_view: str | None = None) -> EncodingResult:
        return self.run(progress, frames=min(SMOKE_FRAMES, self.export["frames"]), check_view=check_view)

    def run(self, progress, frames: int | None = None, rate_id: str = DEFAULT_RATE,
            check_view: str | None = None) -> EncodingResult:
        frames = frames or self.export["frames"]
        fps = int(self.export["fps"])
        seconds, warnings = {}, []
        bitstream_rp0 = self.folder.bitstream_path(self.encode_config, frames, "RP0")

        started = time.time()
        progress(2, f"TMIV encoder on {frames} frames")
        tail = self._run("TmivEncoder", encoder_command(self.tools, self.folder, frames, self.threads),
                         bitstream_rp0.with_suffix(".log"), progress)
        seconds["encoder"] = round(time.time() - started, 1)
        warnings += [l.strip() for l in tail if "Maximum luma samples per frame" in l]

        atlases = read_vsb_info(self.folder, self.encode_config, frames)
        components = [component_of(v) for v in atlases]
        if "geo" not in components:
            raise TmivEncodingError(f"the encoder produced no geometry atlas ({components}): check haveGeometryVideo")
        qps = read_qp_file(self.folder.qp_path())
        started = time.time()
        for n, vsb in enumerate(atlases):
            component = component_of(vsb)
            command = vvenc_command(self.tools, self.folder, self.encode_config, self.mux_config, vsb,
                                    qps[component][rate_id], rate_id, frames, fps, self.threads)
            progress(10 + int(70 * n / len(atlases)),
                     f"VVenC {component} atlas c{vsb['vuh_atlas_id']:02} ({n + 1}/{len(atlases)})")
            self._run(f"vvencFFapp {component} c{vsb['vuh_atlas_id']:02}", command,
                      Path(command[command.index("-b") + 1]).with_suffix(".log"), progress)
        seconds["vvenc"] = round(time.time() - started, 1)

        started = time.time()
        progress(82, f"multiplexer {rate_id}")
        bitstream = self.folder.bitstream_path(self.mux_config, frames, rate_id)
        self._run("TmivMultiplexer", multiplexer_command(self.tools, self.folder, frames, rate_id, self.threads),
                  bitstream.with_suffix(".log"), progress)
        seconds["multiplexer"] = round(time.time() - started, 1)
        size = bitstream.stat().st_size
        result = EncodingResult(frames, rate_id, bitstream, size, 8e-3 * size * fps / frames,
                                [{"component": c, **v} for c, v in zip(components, atlases)], seconds,
                                warnings=warnings)

        if check_view:
            started = time.time()
            progress(88, f"decoder: rendering {check_view}")
            self._run("TmivDecoder", decoder_command(self.tools, self.folder, frames, rate_id, check_view, self.threads,
                                                     output_frames=1),
                      bitstream.with_name(f"decode_{check_view}.log"), progress)
            seconds["decoder"] = round(time.time() - started, 1)
            result.check_view = check_view
            result.check_psnr_db = self._check_psnr(frames, rate_id, check_view)
        progress(100, f"{rate_id}: {size / 1e6:.1f} MB, {result.kbps:.0f} kbps")
        return result

    def _check_psnr(self, frames: int, rate_id: str, view: str) -> float | None:
        """Luma PSNR of the decoded render of a source view vs its own texture (frame 0)."""
        sequence = json.loads(self.folder.sequence_path().read_text(encoding="utf-8"))
        camera = next(c for c in sequence["cameras"] if c["Name"] == view)
        width, height = camera["Resolution"]
        pattern = self.decode_config["outputViewportTexturePathFmt"]
        renders = list(self.folder.path.glob(pattern.format(frames, CONTENT_ID, rate_id, 0, view, width, height, "*")))
        if not renders:
            return None
        render = renders[0]
        if render.stem.endswith("10le"):
            luma = (np.fromfile(str(render), "<u2", count=width * height) >> 2).astype(np.float64)
        else:
            luma = np.fromfile(str(render), np.uint8, count=width * height).astype(np.float64)
        source = np.fromfile(str(self.folder.texture_path(view, width, height)), np.uint8,
                             count=width * height).astype(np.float64)
        error = np.mean((luma - source) ** 2)
        return float(10 * np.log10(255 ** 2 / max(error, 1e-9)))
