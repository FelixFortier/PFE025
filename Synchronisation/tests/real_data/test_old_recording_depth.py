"""TEMPORARY (docs/test_plan_phase3_4.md R4–R8): the 17:21 recording, real DAP + VDA on the GPU.

Writes into <recording>/depth/ (the real output place; recordings/ is gitignored), so the next
steps (3.3+) can reuse the raw depth. About 1.5 min of GPU the first time; R8 reruns instantly.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from depth.camera_movement import measure_camera_movement
from depth.depth_folder import DepthFolder
from depth.depth_job import default_job
from depth.recording_depth_step import RecordingDepthStep
from models.model_adapters import DepthAnyPanoramasAdapter, VideoDepthAnythingAdapter
from models.model_environment import load_model_environments
from recording_files.recording_folder import RecordingFolder
from shared.camera_rig import CameraRig
from shared.camera_settings import load_camera_settings
from shared.external_tool_runner import ExternalToolRunner
from shared.image_preparation import read_colour_image

CONFIG = json.loads((Path(__file__).resolve().parents[2] / "config.json").read_text(encoding="utf-8"))
INSTAS = ["insta360_pro2_1", "insta360_pro2_2", "insta360_pro2_3"]
OTTICAS = ["ottica_4k_1", "ottica_4k_2"]


class Progress:
    def __init__(self):
        self.lines = []

    def __call__(self, pct, msg):
        pass

    def log(self, line):
        self.lines.append(line)


@pytest.fixture(scope="module")
def step(real_paths):
    recording = RecordingFolder(real_paths["recording"])
    rig_path = real_paths["session"] / "alignment" / "rig.json"
    rig = CameraRig.load(rig_path)
    environments = load_model_environments(CONFIG)
    adapters = {c: DepthAnyPanoramasAdapter(environments["dap"]) if c in INSTAS
                else VideoDepthAnythingAdapter(environments["video_depth_anything"]) for c in INSTAS + OTTICAS}
    step = RecordingDepthStep(recording, rig, rig_path, DepthFolder(recording.path), load_camera_settings(CONFIG),
                              adapters, ExternalToolRunner(), default_job(recording, rig, rig_path))
    step.build_timeline()
    return step


def test_r4_r5_no_camera_moved_and_a_shift_is_caught(step):
    results = step.check_cameras_not_moved()
    print({c: m.message for c, m in results.items()})
    assert not any(m.moved for m in results.values())
    assert all(m.match_count >= 50 for m in results.values())
    for camera_id, shift in (("insta360_pro2_1", None), ("ottica_4k_1", 5)):
        entry = step.rig.entry(camera_id)
        still = step.preparer(camera_id).prepare(read_colour_image(entry.calibration_still_path), step._target(camera_id))
        frame = step.read_prepared(camera_id, step.timeline.frame_index[camera_id][0])
        if shift is None:                                     # 1° of yaw on the 1024-wide DAP input
            frame.image_bgr = np.roll(frame.image_bgr, 3, axis=1)
        else:
            frame.image_bgr = cv2.warpAffine(frame.image_bgr, np.float32([[1, 0, shift], [0, 1, 0]]),
                                             frame.image_bgr.shape[1::-1], borderMode=cv2.BORDER_REFLECT)
        moved = measure_camera_movement(camera_id, still, frame, entry.projection, entry.lat_range_deg)
        assert moved.moved, moved.message


def test_r6_prepared_frame_matches_the_prepared_still(step):
    for camera_id in INSTAS + OTTICAS:
        entry = step.rig.entry(camera_id)
        still = step.preparer(camera_id).prepare(read_colour_image(entry.calibration_still_path), step._target(camera_id))
        frame = step.read_prepared(camera_id, step.timeline.frame_index[camera_id][0])
        both = still.valid_mask & frame.valid_mask
        difference = np.abs(still.image_bgr.astype(int) - frame.image_bgr.astype(int)).mean(axis=2)[both]
        print(camera_id, "mean abs difference", round(float(difference.mean()), 2), "valid", round(float(both.mean()), 3))
        assert difference.mean() < 6, camera_id               # same room, same light, 6 h apart


def test_r7_r8_real_models_then_reuse(step):
    started = time.time()
    infos = {c: step.estimate_depth(c, Progress()) for c in INSTAS + OTTICAS}
    first = time.time() - started
    for camera_id, info in infos.items():
        depth, valid = step.depth_folder.open_raw(camera_id)
        values = np.asarray(depth[valid], np.float32)
        print(camera_id, info["model"], depth.shape, f"valid {valid.mean():.3f}",
              f"median {np.median(values):.2f} m, p1 {np.percentile(values, 1):.2f}, p99 {np.percentile(values, 99):.2f}",
              "warnings", info["warnings"])
        assert depth.shape[0] == len(step.frames_to_infer(camera_id)) and valid.mean() > 0.5
        assert 0.5 < np.median(values) < 15
        del depth, valid
    started = time.time()
    for camera_id in INSTAS + OTTICAS:
        step.estimate_depth(camera_id, Progress())
    print(f"first run {first:.0f} s, rerun {time.time() - started:.1f} s")
    assert time.time() - started < 5


def test_r9_reference_read_back_through_both_records(step):
    from pose_calibration.estimation_step import GroupEstimation
    rng = np.random.default_rng(0)
    for camera_id in INSTAS + OTTICAS:
        source = step.rig.entry(camera_id).depth_reference
        calibration = GroupEstimation.load(source.estimation_folder, source.group_name).depth[source.index_in_group]
        reference, target = step.reference_depth(camera_id), step.depth_folder.model_record(camera_id)
        rows, columns = np.nonzero(np.isfinite(reference.depth))
        pick = rng.choice(len(rows), 200, replace=False)
        uv = target.output_to_source_pixel(np.stack([columns[pick] + 0.5, rows[pick] + 0.5], 1))
        uv *= np.array(source.model_record.source_size, float) / np.array(target.source_size, float)
        grid = np.floor(source.model_record.source_to_output_pixel(uv)).astype(int)
        expected = calibration[grid[:, 1], grid[:, 0]] * source.to_metres
        assert np.allclose(reference.depth[rows[pick], columns[pick]], expected, rtol=1e-3), camera_id


def test_r10_scale_fit(step):
    print("\ncamera          | k     | flat  | static | shift m | k per 0-3/3-6/6-9/9+ m | warnings")
    fits = {}
    for camera_id in INSTAS + OTTICAS:
        fit = fits[camera_id] = step.fit_scale(camera_id)
        bands = "/".join(f"{v[0]:.2f}" if v else "-" for v in fit.k_by_distance.values())
        print(f"{camera_id:15} | {fit.k:.3f} | {fit.flatness:.3f} | {fit.static_fraction:.2f}   | "
              f"{fit.shift_m:+.2f}   | {bands:22} | {'; '.join(w.split(': ')[-1] for w in fit.warnings)}")
    for camera_id, fit in fits.items():
        assert 0.7 <= fit.k <= 1.4, f"{camera_id} k {fit.k:.2f}"
        assert fit.static_fraction > 0.8, f"{camera_id} static {fit.static_fraction:.2f}"
        assert not any("radial/planar" in w for w in fit.warnings), f"{camera_id}: {fit.warnings}"
    assert {k for k in step.depth_folder.load_fits() if not k.startswith("_")} == set(fits)   # _summary, _cross_camera: R12


def test_r11_stabilised_static_clip(step):
    print("\ncamera          | ticks | k     | k_t off k | flicker p99 / max | moving | s")
    problems = []
    for camera_id in INSTAS + OTTICAS:
        if camera_id not in step.depth_folder.load_fits():
            step.fit_scale(camera_id)
        started = time.time()
        stats = step.stabilise_depth(camera_id, Progress())
        depth, valid = step.depth_folder.open_final(camera_id)
        always = valid.all(axis=0)
        values = np.asarray(depth, np.float32)[:, always]
        flicker = values.std(axis=0) / values.mean(axis=0)
        k_t_off = max(abs(stats["k_t_min"] / stats["k"] - 1), abs(stats["k_t_max"] / stats["k"] - 1))
        print(f"{camera_id:15} | {depth.shape[0]:5} | {stats['k']:.3f} | {100 * k_t_off:7.2f} % | "
              f"{100 * np.percentile(flicker, 99):.2f} / {100 * flicker.max():.2f} %  | "
              f"{100 * stats['moving_share_median']:.1f} % | {time.time() - started:.0f}")
        if depth.shape[0] != step.timeline.tick_count:
            problems.append(f"{camera_id}: {depth.shape[0]} rows, {step.timeline.tick_count} ticks")
        if np.percentile(flicker, 99) > 0.005:
            problems.append(f"{camera_id}: flicker p99 {100 * np.percentile(flicker, 99):.2f} %")
        if k_t_off > 0.01:
            problems.append(f"{camera_id}: k_t off k by {100 * k_t_off:.1f} %")
        del depth, valid
    assert not problems, problems


def test_r12_whole_block_and_cross_camera(step):
    summary = step.run_all(Progress(), delete_raw=False)          # raw kept: later reruns need no GPU
    fits = step.depth_folder.load_fits()
    print(f"\ndone {summary['cameras_done']} failed {list(summary['cameras_failed'])} "
          f"total {summary['seconds']['total']} s")
    print("camera          | k     | vs others | near m | 10-bit step at 1/5/10 m (mm)")
    for c in summary["cameras_done"]:
        f, p = fits[c], fits[c]["precision_10bit_mm"]
        others = f"{f['scale_vs_other_cameras']:.3f}" if f["scale_vs_other_cameras"] else "-"
        print(f"{c:15} | {f['k']:.3f} | {others:9} | {f['report_near_m']:.2f}   | {p['1 m']} / {p['5 m']} / {p['10 m']}")
    print("pair (A depth seen by B)          | ratio | median err | within 5 %")
    for pair, v in fits["_cross_camera"].items():
        print(f"{pair:33} | {v['ratio']:.3f} | {100 * v['median_error']:6.1f} %  | {100 * v['within_5_pct']:.0f} %")
    assert sorted(summary["cameras_done"]) == sorted(INSTAS + OTTICAS), summary["cameras_failed"]
    assert len(list(step.depth_folder.previews_folder().glob("*.png"))) == 15
