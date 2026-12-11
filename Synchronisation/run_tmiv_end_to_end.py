"""run_tmiv_end_to_end.py – manual end-to-end test (no GUI): a recording + a pose calibration session
→ depth (block 4) → TMIV export → TMIV encoding (fast mode by default) → leave-one-out validation.

Run from Synchronisation/ with the app venv:
    ..\\..\\app_venv314\\Scripts\\python.exe run_tmiv_end_to_end.py
Defaults: the newest recording in recordings/, the newest session in pose_calibration_sessions/ that
has alignment/rig.json, the first 10 s, Instas at half resolution, fast encoding.
Everything goes into <recording>/depth/ and <recording>/tmiv_export/. Prints one line per stage.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def newest(folder: Path, must_have: str | None = None) -> Path:
    candidates = sorted(p for p in folder.iterdir() if p.is_dir() and (must_have is None or (p / must_have).exists()))
    if not candidates:
        raise SystemExit(f"nothing found in {folder}" + (f" with {must_have}" if must_have else ""))
    return candidates[-1]


class Progress:
    """One line per stage step of 25 %, so the output stays short."""

    def __init__(self, stage: str):
        self.stage, self.last, self.started = stage, -25, time.time()

    def __call__(self, pct: int, message: str) -> None:
        if pct >= self.last + 25 or pct >= 100 or self.stage in ("encode", "preview"):
            self.last = pct
            print(f"  [{self.stage} {time.time() - self.started:5.0f} s] {pct:3d}% {message}", flush=True)

    def log(self, line: str) -> None:
        pass


def main() -> None:
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recording", type=Path, help="recording folder (default: newest)")
    parser.add_argument("--session", type=Path, help="pose calibration session (default: newest with a rig)")
    parser.add_argument("--seconds", type=float, default=10.0, help="clip length from the start (default 10)")
    parser.add_argument("--insta-scale", type=float, default=0.5, choices=(1.0, 0.5, 0.25))
    parser.add_argument("--ottica-scale", type=float, default=1.0, choices=(1.0, 0.5, 0.25))
    parser.add_argument("--encoding", default="fast", choices=("fast", "reference"))
    parser.add_argument("--skip-depth", action="store_true", help="reuse the depth already in <recording>/depth")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--skip-export", action="store_true", help="reuse the existing export")
    parser.add_argument("--skip-encode", action="store_true")
    parser.add_argument("--preview", nargs="*", metavar="CAMERA",
                        help="render a virtual camera gliding between two cameras into an MP4 "
                             "(default: the two Otticas; e.g. --preview insta360_pro2_1 ottica_4k_2)")
    parser.add_argument("--preview-frames", type=int, default=60)
    parser.add_argument("--skip-check", action="store_true", help="no decoder check (it decodes the whole first chunk)")
    args = parser.parse_args()

    from depth.depth_folder import DepthFolder
    from depth.depth_job import default_job
    from depth.recording_depth_step import RecordingDepthStep
    from models.model_adapters import DepthAnyPanoramasAdapter, VideoDepthAnythingAdapter
    from models.model_environment import load_model_environments
    from recording_files.recording_folder import RecordingFolder
    from shared.camera_rig import CameraRig
    from shared.camera_settings import load_camera_settings
    from shared.external_tool_runner import ExternalToolRunner
    from tmiv.tmiv_encoding import TmivEncodingPipeline
    from tmiv.tmiv_export_step import TmivExportStep
    from tmiv.tmiv_tools import TmivToolPaths
    from tmiv.tmiv_validation import TmivValidation

    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    recording_path = args.recording or newest(HERE / "recordings")
    session_path = args.session or newest(HERE / "pose_calibration_sessions", "alignment/rig.json")
    rig_path = session_path / "alignment" / "rig.json"
    print(f"recording {recording_path.name}, session {session_path.name}, {args.seconds:g} s, "
          f"Instas x{args.insta_scale:g}, Otticas x{args.ottica_scale:g}, {args.encoding} encoding")
    recording, rig = RecordingFolder(recording_path), CameraRig.load(rig_path)
    settings = load_camera_settings(config)
    tools = TmivToolPaths.from_config(config)
    if tools.missing():
        raise SystemExit(f"TMIV tools missing: {tools.missing()}")
    totals = {}

    if not args.skip_depth:
        started = time.time()
        environments = load_model_environments(config)
        adapters = {c.camera_id: DepthAnyPanoramasAdapter(environments["dap"]) if c.projection != "perspective"
                    else VideoDepthAnythingAdapter(environments["video_depth_anything"]) for c in rig.cameras}
        step = RecordingDepthStep(recording, rig, rig_path, DepthFolder(recording.path), settings, adapters,
                                  ExternalToolRunner(), default_job(recording, rig, rig_path, args.seconds))
        summary = step.run_all(Progress("depth"))
        totals["depth"] = time.time() - started
        print(f"depth: done {summary['cameras_done']}, failed {list(summary['cameras_failed'])}")
        for warning in summary["warnings"][:8]:
            print(f"  warning: {warning[:140]}")

    if args.skip_export:
        export = json.loads((recording_path / "tmiv_export" / "export.json").read_text(encoding="utf-8"))
        print(f"export: reused, {len(export['cameras'])} cameras, {export['frames']} frames")
    else:
        export = run_export(args, recording, rig, settings, tools, totals)

    if not args.skip_encode:
        run_encode(args, recording, settings, tools, export, totals)

    if args.preview is not None:
        from tmiv.tmiv_preview import TmivPreview
        started = time.time()
        ends = args.preview or [c for c in export["cameras"] if c.startswith("ottica")][:2]
        video = TmivPreview(TmivExportStep(recording, settings, tools).folder, tools).run(
            Progress("preview"), ends[0], ends[-1], frames=args.preview_frames)
        totals["preview"] = time.time() - started
        print(f"  preview: {video}")

    print("time: " + ", ".join(f"{k} {v:.0f} s" for k, v in totals.items()))


def run_export(args, recording, rig, settings, tools, totals):
    from tmiv.tmiv_export_step import TmivExportStep
    started = time.time()
    scales = {c.camera_id: args.ottica_scale if c.projection == "perspective" else args.insta_scale for c in rig.cameras}
    export = TmivExportStep(recording, settings, tools, scales=scales, encoding=args.encoding).run_all(Progress("export"))
    totals["export"] = time.time() - started
    print(f"export: {len(export['cameras'])} cameras, {export['frames']} frames at {export['fps']} fps, "
          f"encoding {export['encoding']}")
    for warning in [w for w in export["warnings"] if "fast encoding" in w or "prune" in w]:
        print(f"  warning: {warning[:140]}")
    return export


def run_encode(args, recording, settings, tools, export, totals):
    from tmiv.tmiv_encoding import TmivEncodingPipeline
    from tmiv.tmiv_export_step import TmivExportStep
    from tmiv.tmiv_validation import TmivValidation
    started = time.time()
    folder_check = next((c for c in export["cameras"] if c.startswith("ottica")), export["cameras"][0])
    pipeline = TmivEncodingPipeline(TmivExportStep(recording, settings, tools).folder, tools, threads=os.cpu_count() or 8)
    result = pipeline.run(Progress("encode"), check_view=None if args.skip_check else folder_check)
    totals["encode"] = time.time() - started
    check = f"{result.check_psnr_db:.1f} dB" if result.check_psnr_db is not None else "no render"
    print(f"encode: {result.mode}, {result.chunks} chunk(s), {result.workers} encoder(s) at once, "
          f"{result.bitstream_bytes / 1e6:.1f} MB = {result.kbps:.0f} kbps, check {result.check_view}: {check}")
    for warning in result.warnings:
        print(f"  warning: {warning[:140]}")
    print(f"  bitstream: {result.bitstream}")

    if not args.skip_validation:
        started = time.time()
        report = TmivValidation(pipeline.folder, tools).run_all(Progress("validate"))
        totals["validate"] = time.time() - started
        for row in report["results"]:
            print(f"  {row['camera']:18s} rebuilt from the others: {row['psnr_db']:5.1f} dB, SSIM {row['ssim']:.2f}")
        print(f"  images: {pipeline.folder.path / 'validation'}")
    print(f"  encode {totals['encode'] / export['frames']:.2f} s per frame")


if __name__ == "__main__":
    main()
