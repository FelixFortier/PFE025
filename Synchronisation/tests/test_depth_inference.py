"""Block 4, 3.2: prepare → chunked inference → depth/raw, resume, cancel; camera-moved check (4.3).
FAKE models (small scripts in the real output formats) read the frame number drawn in each PNG,
so the tests see exactly which frames reached the model, in which order.
Test plan: docs/test_plan_phase3_4.md U5, U7–U9, U22."""
import textwrap

import cv2
import numpy as np
import pytest

from depth.camera_movement import measure_camera_movement
from depth.depth_folder import DepthFolder
from depth.depth_inference import overlap_ratio, plan_chunks
from depth.recording_depth_step import RecordingDepthStep
from depth.recording_timeline import DepthJobSettings
from models.model_adapters import (DepthAnyPanoramasAdapter, ModelRunCancelled, ModelRunError,
                                   VideoDepthAnythingAdapter)
from shared.external_tool_runner import ExternalToolRunner
from shared.image_preparation import ImagePreparationRecord, PreparedImage
from synthetic_recording import SyntheticRecordingPlan, frame_number_in, settings, write_synthetic_recording
from test_depth_selection import make_rig
from test_model_adapters import _environment

# reads the frame number drawn in a PNG's top-left block (as synthetic_recording.frame_number_in)
READ_NUMBER = """
import cv2, numpy as np
def number(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    h, w = image.shape[:2]
    block = image[:max(1, h // 8), :max(1, w // 8)]
    return int(round((float(block.mean()) - 16) / 8)) % 28
"""

FAKE_DAP = READ_NUMBER + """
import argparse, os, sys, time
p = argparse.ArgumentParser(); p.add_argument("--frames-dir"); p.add_argument("--output-dir")
p.add_argument("--checkpoint"); p.add_argument("--input-height", type=int); p.add_argument("--fp16", action="store_true")
a = p.parse_args()
MODE
names = sorted(f for f in os.listdir(a.frames_dir) if f.endswith(".png"))
with open(CALLS, "a") as log:
    log.write(",".join(n[:-4] for n in names) + "\\n")
for f in names:
    np.save(os.path.join(a.output_dir, f[:-4] + "_dap_raw.npy"),
            np.full((512, 1024), (number(os.path.join(a.frames_dir, f)) + 1) / 100.0, np.float32))
"""

FAKE_VDA = READ_NUMBER + """
import argparse, glob, os
p = argparse.ArgumentParser(); p.add_argument("--frames-dir"); p.add_argument("--output")
p.add_argument("--checkpoint"); p.add_argument("--encoder"); p.add_argument("--input-size", type=int)
p.add_argument("--fp16", action="store_true")
a = p.parse_args()
frames = sorted(glob.glob(os.path.join(a.frames_dir, "*.png")))
first = os.path.basename(frames[0])[:-4]
with open(CALLS, "a") as log:
    log.write(",".join(os.path.basename(f)[:-4] for f in frames) + "\\n")
scale = 1.0 if first == "000000" else 2.0             # a later chunk comes out at another scale
h, w = cv2.imdecode(np.fromfile(frames[0], np.uint8), cv2.IMREAD_COLOR).shape[:2]
np.savez(a.output, depths=np.stack([np.full((h, w), (number(f) + 1.0) * scale, np.float32) for f in frames]))
"""


class Progress:
    def __init__(self, on_call=None):
        self.lines, self.on_call = [], on_call

    def __call__(self, pct, msg):
        if self.on_call:
            self.on_call(pct, msg)

    def log(self, line):
        self.lines.append(line)


def fake(tmp_path, monkeypatch, name, body, mode=""):
    calls = tmp_path / f"{name}_calls.txt"
    script = tmp_path / "runners" / f"{name}.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(textwrap.dedent(body).replace("CALLS", repr(str(calls))).replace("MODE", mode), encoding="utf-8")
    adapter_class = DepthAnyPanoramasAdapter if name == "dap" else VideoDepthAnythingAdapter
    monkeypatch.setattr(adapter_class, "_script", lambda self: script)
    return adapter_class(_environment(tmp_path, name)), calls


def make_step(tmp_path, adapters, plan, cameras, clip=None):
    camera_settings = settings()
    recording = write_synthetic_recording(tmp_path / "rec", plan)
    rig, rig_path = make_rig(tmp_path / "session", camera_settings)
    job = DepthJobSettings(0.0, clip or plan.seconds, list(cameras))
    step = RecordingDepthStep(recording, rig, rig_path, DepthFolder(recording.path), camera_settings,
                              adapters, ExternalToolRunner(), job)
    step.build_timeline()
    return step


def recorded_numbers(step, camera_id):
    video = step.recording.open_video(camera_id)
    return [frame_number_in(video.read_bgr(int(i))) for i in step.frames_to_infer(camera_id)]


# ── chunks ──

def test_chunk_plan_and_overlap_ratio():
    assert plan_chunks(10, 4) == [(0, 4), (4, 8), (8, 10)]
    assert plan_chunks(20, 10, 4) == [(0, 10), (6, 16), (12, 20)]
    assert plan_chunks(3, 300, 32) == [(0, 3)]
    with pytest.raises(ValueError):
        plan_chunks(10, 4, 4)
    kept = np.full((2, 4, 4), 3.0)
    assert overlap_ratio(kept, kept / 2, np.ones((2, 4, 4), bool)) == pytest.approx(2.0)
    assert overlap_ratio(kept, kept, np.zeros((2, 4, 4), bool)) is None


# ── U5, U7, U8: the right frames, once, in order; resume ──

def test_only_new_frames_reach_the_model_in_order_and_a_rerun_is_skipped(tmp_path, monkeypatch):
    dap, calls = fake(tmp_path, monkeypatch, "dap", FAKE_DAP)
    plan = SyntheticRecordingPlan(seconds=1.0, camera_rates={"insta_1": 30.0, "insta_2": 10.0, "ottica_1": 30.0})
    step = make_step(tmp_path, {"insta_1": dap, "insta_2": dap}, plan, ["insta_1", "insta_2"])
    step.chunk_sizes["image"] = 4
    assert step.timeline.fps == 10                                     # insta_2 sets the pace

    info = step.estimate_depth("insta_2", Progress())
    numbers = recorded_numbers(step, "insta_2")
    assert numbers == list(range(len(numbers)))                         # each new image once, in time order
    depth, valid = step.depth_folder.open_raw("insta_2")
    assert depth.dtype == np.float16 and depth.shape == (len(numbers), 512, 1024) and valid.all()
    assert np.allclose(depth[:, 100, 100], np.array(numbers) + 1)      # result i = recorded frame i
    assert [len(line.split(",")) for line in calls.read_text().splitlines()] == [4, 4, 2]   # chunks of 4
    assert info["chunks"] == [[0, 4], [4, 8], [8, 10]] or info["chunks"] == [(0, 4), (4, 8), (8, 10)]
    assert step.depth_folder.model_record("insta_2").output_size == (1024, 512)
    assert not step.depth_folder.work_folder("insta_2").exists()       # scratch PNGs deleted

    del depth, valid                                                    # Windows: release the mapped files
    step.estimate_depth("insta_2", Progress())                          # same inputs: reused
    assert len(calls.read_text().splitlines()) == 3

    step.job.clip_end_s = 0.5                                           # another clip: computed again
    step.build_timeline()
    step.estimate_depth("insta_2", Progress())
    assert len(calls.read_text().splitlines()) == 5


def test_video_model_chunks_overlap_and_are_joined_at_one_scale(tmp_path, monkeypatch):
    vda, calls = fake(tmp_path, monkeypatch, "vda", FAKE_VDA)
    plan = SyntheticRecordingPlan(seconds=0.7, camera_rates={"insta_1": 30.0, "ottica_1": 30.0})
    step = make_step(tmp_path, {"ottica_1": vda}, plan, ["ottica_1"])
    step.chunk_sizes.update(video=10, overlap=4)
    info = step.estimate_depth("ottica_1", Progress())
    frames = len(step.frames_to_infer("ottica_1"))
    assert frames == 21 and info["chunks"] in ([[0, 10], [6, 16], [12, 21]], [(0, 10), (6, 16), (12, 21)])
    depth, _ = step.depth_folder.open_raw("ottica_1")
    assert depth.shape == (21, 28, 48)
    assert np.allclose(depth[:, 5, 5], np.array(recorded_numbers(step, "ottica_1")) + 1.0)   # no jump at the joins
    assert info["overlap_ratios"] == pytest.approx([0.5, 0.5])       # every later chunk came out ×2
    assert any("jumped by -50 %" in w for w in info["warnings"])


# ── U9: cancel and failure leave nothing marked done ──

def test_cancel_and_failure_leave_the_camera_not_done(tmp_path, monkeypatch):
    dap, calls = fake(tmp_path, monkeypatch, "dap", FAKE_DAP)
    plan = SyntheticRecordingPlan(seconds=0.4, camera_rates={"insta_1": 30.0, "ottica_1": 30.0})
    step = make_step(tmp_path, {"insta_1": dap}, plan, ["insta_1"])
    step.chunk_sizes["image"] = 4
    with pytest.raises(ModelRunCancelled):
        step.estimate_depth("insta_1", Progress(on_call=lambda pct, msg: step.cancel() if "frame 6/" in msg else None))
    assert step.depth_folder.raw_info("insta_1") is None

    crash, _ = fake(tmp_path, monkeypatch, "dap", FAKE_DAP, mode="sys.exit('[dap-runner] ERROR: out of memory')")
    step = make_step(tmp_path / "again", {"insta_1": crash}, plan, ["insta_1"])
    with pytest.raises(ModelRunError, match="out of memory"):
        step.estimate_depth("insta_1", Progress())
    assert step.depth_folder.raw_info("insta_1") is None


# ── U22: camera moved ──

def textured(width, height, seed=3):
    rng = np.random.default_rng(seed)
    image = cv2.resize(rng.integers(0, 255, (height // 8, width // 8, 3), dtype=np.uint8), (width, height),
                       interpolation=cv2.INTER_CUBIC)
    return np.clip(image.astype(int) + rng.integers(-20, 20, image.shape), 0, 255).astype(np.uint8)


def prepared(image):
    h, w = image.shape[:2]
    return PreparedImage(image, np.ones((h, w), bool),
                         ImagePreparationRecord("c", (w, h), None, (0, 0, w, h), (w, h), 1.0, 1.0, False))


def test_camera_moved_check_names_the_moved_camera_only():
    panorama = textured(1024, 512)
    same = measure_camera_movement("insta", prepared(panorama), prepared(panorama.copy()), "equirect")
    assert not same.moved and same.rotation_deg < 0.05 and same.match_count > 100
    turned = measure_camera_movement("insta", prepared(panorama), prepared(np.roll(panorama, 2, axis=1)), "equirect")
    assert turned.moved and turned.rotation_deg == pytest.approx(2 * 360 / 1024, abs=0.1)

    view = textured(640, 360, seed=5)
    still = measure_camera_movement("ottica", prepared(view), prepared(view.copy()), "perspective")
    assert not still.moved and still.shift_px < 0.5
    shifted = cv2.warpAffine(view, np.float32([[1, 0, 5], [0, 1, 0]]), (640, 360), borderMode=cv2.BORDER_REFLECT)
    moved = measure_camera_movement("ottica", prepared(view), prepared(shifted), "perspective")
    assert moved.moved and moved.shift_px == pytest.approx(5, abs=0.5) and "MOVED" in moved.message

    blank = np.full((360, 640, 3), 128, np.uint8)
    unknown = measure_camera_movement("ottica", prepared(blank), prepared(blank), "perspective")
    assert not unknown.moved and "can't tell" in unknown.message
