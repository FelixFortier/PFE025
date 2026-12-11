"""TEMPORARY (docs/test_plan_phase3_4.md): phase 4 on the 17:21 recording. Writes into
<recording>/tmiv_export/ (recordings/ is gitignored)."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from depth.depth_folder import DepthFolder
from intrinsics.intrinsics_profile import load_lens_profile
from recording_files.recording_folder import RecordingFolder
from shared.camera_settings import load_camera_settings
from shared.image_preparation import FULL_RESOLUTION, CameraImagePreparer, load_static_mask, read_colour_image
from tmiv.tmiv_textures import write_texture_video

CONFIG = json.loads((Path(__file__).resolve().parents[2] / "config.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def export(real_paths):
    recording = RecordingFolder(real_paths["recording"])
    depth = DepthFolder(recording.path)
    return recording, depth.load_rig(), depth.load_timeline(), load_camera_settings(CONFIG)


def ncc(a, b, mask):
    a, b = a[mask].astype(float), b[mask].astype(float)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def test_textures_upright_undistorted_and_like_the_stills(export):
    recording, rig, timeline, settings = export
    print("\ncamera          | frames | MB    | turned | undistorted | NCC vs still | s")
    problems = []
    for entry in rig.cameras:
        camera_id, s = entry.camera_id, settings[entry.camera_id]
        preparer = CameraImagePreparer(s, load_static_mask(s), load_lens_profile(s))
        width, height = recording.manifest.cameras[camera_id].resolution
        path = recording.path / "tmiv_export" / "T01" / f"{camera_id}_texture_{width}x{height}_yuv420p.yuv"
        started = time.time()
        record = write_texture_video(recording.open_video(camera_id), timeline.frame_index[camera_id], path,
                                     recording.manifest.cameras[camera_id].flip != s.flip,
                                     preparer.undistortion_maps(width, height), preparer.eye_rows(height),
                                     tuple(entry.texture_resolution))
        frame0 = np.fromfile(str(path), np.uint8, count=width * height * 3 // 2).reshape(height * 3 // 2, width)
        still = preparer.prepare(read_colour_image(entry.calibration_still_path), FULL_RESOLUTION)
        luma_still = cv2.cvtColor(still.image_bgr, cv2.COLOR_BGR2GRAY)
        score = ncc(frame0[:height], luma_still, still.valid_mask)
        print(f"{camera_id:15} | {record['frames']:6} | {record['bytes'] / 1e6:5.0f} | {str(record['turned']):6} | "
              f"{str(record['undistorted']):11} | {score:.3f}        | {time.time() - started:.0f}")
        if score < 0.9:
            problems.append(f"{camera_id}: NCC {score:.3f}")
        if record["frames"] != timeline.tick_count:
            problems.append(f"{camera_id}: {record['frames']} frames, {timeline.tick_count} ticks")
    assert not problems, problems


def test_depth_videos(export):
    from tmiv.tmiv_conventions import choose_near
    from tmiv.tmiv_depth import DepthUpsampler, write_depth_video
    recording, rig, timeline, settings = export
    folder = DepthFolder(recording.path)
    print("\ncamera          | near m | invalid | closer than near | MB    | s")
    for entry in rig.cameras:
        depth, valid = folder.open_final(entry.camera_id)
        record = folder.model_record(entry.camera_id)
        width, height = entry.texture_resolution
        wraps = entry.projection != "perspective" and record.crop_box[0] == 0 and record.crop_box[2] == record.source_size[0]
        started = time.time()
        upsampler = DepthUpsampler.build(record, (width, height), record.eye_rows[0] if record.eye_rows else 0, wraps)
        near = choose_near(depth, valid)
        result = write_depth_video(depth, valid, upsampler, near,
                                   recording.path / "tmiv_export" / "T01" / f"{entry.camera_id}_depth_{width}x{height}_yuv420p16le.yuv")
        print(f"{entry.camera_id:15} | {near:.2f}   | {100 * result['invalid']:5.1f} % | {100 * result['closer_than_near']:5.2f} %          | "
              f"{result['bytes'] / 1e6:5.0f} | {time.time() - started:.0f}")
        assert result["frames"] == timeline.tick_count and result["invalid"] < 0.05
        del depth, valid


@pytest.mark.parametrize("target", ["ottica_4k_1"])
def test_leave_one_out_render(export, target):
    from shared.external_tool_runner import ExternalToolRunner
    from tmiv.tmiv_conventions import build_sequence_config, build_tmiv_camera
    from tmiv.tmiv_synthetic_test import RENDER_CONFIG, luma_psnr, read_luma
    from tmiv.tmiv_tools import TmivToolPaths
    recording, rig, timeline, settings = export
    folder, export_folder = DepthFolder(recording.path), (recording.path / "tmiv_export").resolve()
    cameras = []
    for entry in rig.cameras:
        depth = np.fromfile(str(export_folder / "T01" / f"{entry.camera_id}_depth_{entry.texture_resolution[0]}x"
                                f"{entry.texture_resolution[1]}_yuv420p16le.yuv"), "<u2", count=1)
        from tmiv.tmiv_conventions import choose_near
        d, v = folder.open_final(entry.camera_id)
        cameras.append(build_tmiv_camera(entry, choose_near(d, v))[0])
        del d, v
    sequence = build_sequence_config(cameras, timeline.fps, timeline.tick_count, "T01")
    sequence["sourceCameraNames"] = [c["Name"] for c in cameras if c["Name"] != target]
    sequence["sourceCameraIds"] = list(range(len(sequence["sourceCameraNames"])))
    (export_folder / "sequences").mkdir(exist_ok=True)
    (export_folder / "sequences" / "T01.json").write_text(json.dumps(sequence, indent=2), encoding="utf-8")
    (export_folder / "render.json").write_text(json.dumps(RENDER_CONFIG, indent=2), encoding="utf-8")
    for old in (export_folder / "render").glob("*.yuv") if (export_folder / "render").exists() else []:
        old.unlink()
    tools, lines, started = TmivToolPaths.from_config(CONFIG), [], time.time()
    code = ExternalToolRunner().run([str(tools.renderer), "-c", str(export_folder / "render.json"),
                                     "-p", "inputDirectory", str(export_folder), "-p", "outputDirectory", str(export_folder),
                                     "-p", "configDirectory", str(export_folder),
                                     "-s", "T01", "-n", "1", "-N", "1", "-f", "0", "-r", "R0", "-v", target],
                                    working_folder=export_folder, on_output_line=lines.append)
    entry = rig.entry(target)
    width, height = entry.texture_resolution
    outputs = list((export_folder / "render").glob(f"T01_{target}_tex_*.yuv"))
    assert code == 0 and len(outputs) == 1, lines[-3:]
    rendered = read_luma(outputs[0], width, height)
    real = np.fromfile(str(export_folder / "T01" / f"{target}_texture_{width}x{height}_yuv420p.yuv"), np.uint8,
                       count=width * height).reshape(height, width)
    covered = rendered > 0
    gain = np.polyfit(rendered[covered].astype(float), real[covered].astype(float), 1)
    psnr = luma_psnr(np.clip(np.polyval(gain, rendered.astype(float)), 0, 255), real, covered)
    cv2.imencode(".jpg", np.vstack([real, rendered]))[1].tofile(str(export_folder / f"leave_one_out_{target}.jpg"))
    print(f"\n{target}: rendered from the 4 others: {psnr:.1f} dB (exposure-normalised) on "
          f"{100 * covered.mean():.0f} % of the view, {time.time() - started:.0f} s")


def test_export_run_all(export):
    from tmiv.tmiv_export_step import TmivExportStep
    from tmiv.tmiv_tools import TmivToolPaths
    recording, rig, timeline, settings = export
    step = TmivExportStep(recording, settings, TmivToolPaths.from_config(CONFIG))
    result = step.run_all(lambda pct, msg: None)
    print(f"\n{len(result['cameras'])} cameras, {result['frames']} frames at {result['fps']} fps, "
          f"{sum(f['texture']['bytes'] + f['depth']['bytes'] for f in result['files'].values()) / 1e9:.2f} GB, "
          f"{result['seconds']} s")
    for w in result["warnings"]:
        print("  warning:", w[:150])
    assert result["cameras"] == [c.camera_id for c in rig.cameras] and step.folder.export_json_path().is_file()
