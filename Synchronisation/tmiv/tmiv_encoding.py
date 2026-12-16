"""tmiv_encoding.py – block 5.7: TmivEncoder → vvencFFapp (every texture AND geometry atlas) →
TmivMultiplexer (RPn ≠ RP0) → TmivDecoder rendering one source view (the check).

Same command lines as TMIV's encode.py (tmiv_commands). Every program runs through
ExternalToolRunner (cancel kills it); each one's output goes to a .log next to its output, and
the last lines are kept for the error message. A smoke test = the same chain on the first
SMOKE_FRAMES frames (output folders are named by frame count: A8/… vs A<frames>/…).

Two modes, chosen by the export (export.json "encoding"):
- reference: TMIV's CTC chain as is, one encoder process (≈ 22 s per frame on our rig);
- fast (speed study 2026-12-11): the clip is cut into chunks of CHUNK_FRAMES (= the intra period);
  each chunk is encoded by its own TmivEncoder process (several at once: TMIV uses ~1 core), its
  atlases by VVenC `faster` (all at once), then muxed; the muxed chunks are JOINED into one
  stream (every chunk after the first without its 1-byte sample-stream header; checked: TMIV
  decodes the joined stream). Each chunk's raw atlases are deleted once encoded. The decoder check
  runs on the first chunk only (decoding costs ~12 s per frame).
"""
from __future__ import annotations

import ctypes
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from shared.external_tool_runner import ExternalToolRunner
from tmiv.tmiv_commands import (component_of, decoder_command, encoder_command, multiplexer_command,
                                read_vsb_info, video_data_path, vvenc_command)
from tmiv.tmiv_export import CONTENT_ID, TmivExportFolder, read_qp_file
from tmiv.tmiv_tools import TmivToolPaths

SMOKE_FRAMES = 8
DEFAULT_RATE = "RP1"
CHUNK_FRAMES = 32                       # = intraPeriod of the CTC config: chunks start on intra frames
FAST_PRESET = "randomaccess_faster.cfg"
VVENC_THREADS = 4                       # per atlas; all atlases of a chunk at once
# Encoder memory (measured, 7.4 M luma samples of views): 0.35 GB + 0.1 GB per frame of the chunk.
GB_BASE, GB_PER_FRAME, MEASURED_VIEW_SAMPLES = 0.35, 0.1, 7.37e6


def free_memory_gb() -> float:
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "available", "totalPage", "availablePage",
                                              "totalVirtual", "availableVirtual", "extended")]
    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.available / 1e9


def encoder_workers(chunk_count: int, chunk_frames: int, view_samples: float, cpus: int, free_gb: float) -> int:
    """How many encoder processes at once: one per chunk, at most cpus − 2, and 80 % of the free memory."""
    per_process = GB_BASE + GB_PER_FRAME * chunk_frames * view_samples / MEASURED_VIEW_SAMPLES
    return max(1, min(chunk_count, cpus - 2, int(0.8 * free_gb / per_process)))


def chunk_ranges(frames: int, chunk_frames: int = CHUNK_FRAMES) -> list[tuple[int, int]]:
    """(start, count) per chunk."""
    return [(start, min(chunk_frames, frames - start)) for start in range(0, frames, chunk_frames)]


def join_bitstreams(parts: list[Path], output: Path) -> int:
    """One V3C sample stream from several: the first whole, the others without their 1-byte header."""
    data = [Path(p).read_bytes() for p in parts]
    if any(d[:1] != data[0][:1] for d in data):
        raise TmivEncodingError("the chunk bitstreams have different sample-stream headers: cannot join")
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "wb") as out:
        out.write(data[0])
        for d in data[1:]:
            out.write(d[1:])
    return output.stat().st_size


class ChunkFolder(TmivExportFolder):
    """Output folder of one chunk; sources, configs and sequences stay in the export folder."""

    def __init__(self, export: TmivExportFolder, index: int):
        self.export = export
        self.path = export.path / "chunks" / f"c{index:03}"

    @property
    def input_dir(self) -> Path:
        return self.export.path

    @property
    def config_dir(self) -> Path:
        return self.export.path

    def config_path(self, name: str) -> Path:
        return self.export.config_path(name)

    def sequence_path(self) -> Path:
        return self.export.sequence_path()

    def texture_path(self, camera_id: str, width: int, height: int) -> Path:
        return self.export.texture_path(camera_id, width, height)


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
    mode: str = "reference"
    chunks: int = 1
    workers: int = 1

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
        self.mode = self.export.get("encoding", "reference")
        self._runners: list = []
        self._lock = threading.Lock()
        self._cancelled = False
        self.check_warnings: list[str] = []

    def cancel(self) -> None:
        self._cancelled = True
        self.runner.cancel()
        with self._lock:
            for runner in self._runners:
                runner.cancel()

    def _new_runner(self):
        """A runner for one parallel program (the injected one's class), cancelled with the rest."""
        runner = type(self.runner)()
        with self._lock:
            self._runners.append(runner)
        return runner

    def _run(self, name: str, command: list[str], log_path: Path, progress, runner=None) -> list[str]:
        """Runs one program; its output → log file (+ progress.log for the main runner). Raises on
        failure or cancel."""
        runner = runner or self.runner
        if self._cancelled:
            from models.model_adapters import ModelRunCancelled
            raise ModelRunCancelled(f"{name} cancelled")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        tail: list[str] = []
        with open(log_path, "w", encoding="utf-8") as log:
            log.write(" ".join(command) + "\n")

            def on_line(line):
                log.write(line + "\n")
                tail.append(line)
                del tail[:-20]
                if runner is self.runner and progress is not None:
                    progress.log(line)
            code = runner.run(command, working_folder=self.folder.path, on_output_line=on_line)
        if getattr(runner, "was_cancelled", False) or self._cancelled:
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
        if self.mode == "fast":
            return self.run_fast(progress, frames, rate_id, check_view)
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
                                    qps[component][rate_id], rate_id, frames, fps, self.threads, recon=False)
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
            result.warnings += self.check_warnings
        progress(100, f"{rate_id}: {size / 1e6:.1f} MB, {result.kbps:.0f} kbps")
        return result

    # ---- fast mode -------------------------------------------------------------------------------
    def run_fast(self, progress, frames: int | None = None, rate_id: str = DEFAULT_RATE,
                 check_view: str | None = None, chunk_frames: int = CHUNK_FRAMES) -> EncodingResult:
        frames = frames or self.export["frames"]
        chunks = chunk_ranges(frames, chunk_frames)
        sequence = json.loads(self.folder.sequence_path().read_text(encoding="utf-8"))
        samples = sum(c["Resolution"][0] * c["Resolution"][1] for c in sequence["cameras"])
        import os
        workers = encoder_workers(len(chunks), chunk_frames, samples, os.cpu_count() or 4, free_memory_gb())
        shutil.rmtree(self.folder.path / "chunks", ignore_errors=True)
        progress(1, f"{len(chunks)} chunk(s) of up to {chunk_frames} frames, {workers} encoder(s) at once")
        started, records = time.time(), {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self._encode_chunk, n, start, count, rate_id): n
                       for n, (start, count) in enumerate(chunks)}
            try:
                for future in as_completed(futures):
                    records[futures[future]] = future.result()
                    progress(2 + int(85 * len(records) / len(chunks)), f"chunk {len(records)}/{len(chunks)} encoded")
            except BaseException:
                self.cancel()
                raise
        seconds = {"chunks": round(time.time() - started, 1)}
        bitstream = self.folder.bitstream_path(self.mux_config, frames, rate_id)
        size = join_bitstreams([records[n]["bitstream"] for n in range(len(chunks))], bitstream)
        fps = int(self.export["fps"])
        result = EncodingResult(frames, rate_id, bitstream, size, 8e-3 * size * fps / frames, records[0]["atlases"],
                                seconds, mode="fast", chunks=len(chunks), workers=workers)
        if check_view:
            started = time.time()
            first = ChunkFolder(self.folder, 0)
            count = chunks[0][1]
            progress(90, f"decoder: rendering {check_view} from the first chunk")
            self._run("TmivDecoder", decoder_command(self.tools, first, count, rate_id, check_view, self.threads,
                                                     output_frames=1),
                      first.bitstream_path(self.mux_config, count, rate_id).with_name(f"decode_{check_view}.log"),
                      progress)
            seconds["decoder"] = round(time.time() - started, 1)
            result.check_view = check_view
            result.check_psnr_db = self._check_psnr(count, rate_id, check_view, first)
            result.warnings += self.check_warnings
        progress(100, f"{rate_id}: {size / 1e6:.1f} MB, {result.kbps:.0f} kbps, {seconds['chunks']:.0f} s")
        return result

    def _encode_chunk(self, index: int, start: int, count: int, rate_id: str) -> dict:
        """Encoder → VVenC (all atlases at once) → mux for one chunk; raw atlases deleted after."""
        chunk = ChunkFolder(self.folder, index)
        started = time.time()
        self._run(f"TmivEncoder chunk {index}", encoder_command(self.tools, chunk, count, 1, start_frame=start),
                  chunk.bitstream_path(self.encode_config, count, "RP0").with_suffix(".log"), None, self._new_runner())
        atlases = read_vsb_info(chunk, self.encode_config, count)
        components = [component_of(v) for v in atlases]
        if "geo" not in components:
            raise TmivEncodingError(f"the encoder produced no geometry atlas ({components}): check haveGeometryVideo")
        qps = read_qp_file(self.folder.qp_path())
        fps = int(self.export["fps"])
        commands = [vvenc_command(self.tools, chunk, self.encode_config, self.mux_config, v,
                                  qps[component_of(v)][rate_id], rate_id, count, fps, VVENC_THREADS, preset=FAST_PRESET,
                                  recon=False)
                    for v in atlases]
        with ThreadPoolExecutor(max_workers=len(commands)) as pool:
            jobs = [pool.submit(self._run, f"vvencFFapp chunk {index} {c}", cmd,
                                Path(cmd[cmd.index("-b") + 1]).with_suffix(".log"), None, self._new_runner())
                    for c, cmd in zip(components, commands)]
            for job in jobs:
                job.result()
        bitstream = chunk.bitstream_path(self.mux_config, count, rate_id)
        self._run(f"TmivMultiplexer chunk {index}", multiplexer_command(self.tools, chunk, count, rate_id, 1),
                  bitstream.with_suffix(".log"), None, self._new_runner())
        for v in atlases:
            video_data_path(chunk, self.encode_config, count, v).unlink(missing_ok=True)
        return {"bitstream": bitstream, "atlases": [{"component": c, **v} for c, v in zip(components, atlases)],
                "seconds": round(time.time() - started, 1)}

    def _check_psnr(self, frames: int, rate_id: str, view: str, folder: TmivExportFolder | None = None) -> float | None:
        """Luma PSNR of the decoded render of a source view vs its own texture (frame 0)."""
        sequence = json.loads(self.folder.sequence_path().read_text(encoding="utf-8"))
        camera = next(c for c in sequence["cameras"] if c["Name"] == view)
        width, height = camera["Resolution"]
        pattern = self.decode_config["outputViewportTexturePathFmt"]
        renders = list((folder or self.folder).path.glob(
            pattern.format(frames, CONTENT_ID, rate_id, 0, view, width, height, "*")))
        if not renders:
            return None
        render = renders[0]
        if render.stem.endswith("10le"):
            luma = (np.fromfile(str(render), "<u2", count=width * height) >> 2).astype(np.float64)
        else:
            luma = np.fromfile(str(render), np.uint8, count=width * height).astype(np.float64)
        source = np.fromfile(str(self.folder.texture_path(view, width, height)), np.uint8,
                             count=width * height * 3 // 2).astype(np.float64)
        error = np.mean((luma - source[:width * height]) ** 2)
        if not render.stem.endswith("10le"):                 # colour planes: catches a wrong chroma range
            chroma = np.fromfile(str(render), np.uint8, count=width * height * 3 // 2)[width * height:].astype(np.float64)
            shift = abs(chroma.mean() - source[width * height:].mean())
            if shift > 10:
                self.check_warnings.append(f"decoded colour is off: mean U/V differs by {shift:.0f} levels from the source")
        return float(10 * np.log10(255 ** 2 / max(error, 1e-9)))
