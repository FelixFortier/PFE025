"""Step 4: ExternalToolRunner, model environments and the 4 adapters.

The adapters are run end to end against FAKE models: small scripts run with this test's own
Python that write output files in the real formats (checked against the real programs:
panovggt_api/result.py, vggt_test/tools/run_vggt.py, model_runners/run_dap.py and
run_video_depth_anything.py). The real models are run separately (step 4 live check).
"""
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from models.model_adapters import (DepthAnyPanoramasAdapter, ModelRunCancelled, ModelRunError, PanoVGGTAdapter,
                                   VGGTAdapter, VideoDepthAnythingAdapter, invert_world_to_camera, run_model)
from models.model_environment import ModelEnvironmentSettings, check_model_environment, load_model_environments
from shared.external_tool_runner import CANCELLED_EXIT_CODE, ExternalToolRunner
from shared.image_preparation import FULL_RESOLUTION, ImagePreparationRecord, PreparedImage


def _environment(tmp_path: Path, name="fake") -> ModelEnvironmentSettings:
    repository = tmp_path / "repo"
    repository.mkdir(exist_ok=True)
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"x")
    return ModelEnvironmentSettings(name, Path(sys.executable), repository, checkpoint)


def _image(width, height, value=0) -> PreparedImage:
    record = ImagePreparationRecord("cam", (width, height), None, (0, 0, width, height), (width, height), 1.0, 1.0, False)
    return PreparedImage(np.full((height, width, 3), value, np.uint8), np.ones((height, width), bool), record)


def _write_script(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


# ── ExternalToolRunner ──────────────────────────────────────────────────────

def test_runner_streams_lines_sets_environment_and_returns_exit_code(tmp_path):
    script = _write_script(tmp_path / "echo.py", """
        import os, sys
        print("é line one")
        print("PYTHONUNBUFFERED", os.environ["PYTHONUNBUFFERED"], "CUDA", os.environ["CUDA_VISIBLE_DEVICES"])
        print("PATH starts", os.environ["PATH"].split(os.pathsep)[0])
        print("cwd", os.getcwd())
        print("to stderr", file=sys.stderr)
        sys.exit(3)
    """)
    lines = []
    code = ExternalToolRunner().run([sys.executable, str(script)], tmp_path, lines.append,
                                    {"PATH": r"C:\first folder"})
    assert code == 3
    assert lines[0] == "é line one"
    assert "PYTHONUNBUFFERED 1 CUDA 0" in lines
    assert r"PATH starts C:\first folder" in lines
    assert f"cwd {tmp_path}" in lines
    assert "to stderr" in lines


def test_runner_cancel_kills_the_process_tree(tmp_path):
    script = _write_script(tmp_path / "slow.py", """
        import subprocess, sys, time
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])   # a child that would survive a plain kill
        print("started", flush=True)
        time.sleep(60)
    """)
    runner = ExternalToolRunner()
    started = threading.Event()
    result = {}

    def run():
        result["code"] = runner.run([sys.executable, str(script)], tmp_path,
                                    lambda line: started.set() if line == "started" else None)
    thread = threading.Thread(target=run)
    begin = time.monotonic()
    thread.start()
    assert started.wait(20)
    runner.cancel()
    thread.join(20)
    assert not thread.is_alive(), "run() did not return after cancel (a child kept the pipe open?)"
    assert result["code"] == CANCELLED_EXIT_CODE and runner.was_cancelled
    assert time.monotonic() - begin < 30


# ── environments ────────────────────────────────────────────────────────────

def test_model_environments_load_and_file_check(tmp_path):
    warnings = []
    environments = load_model_environments({"model_environments": {
        "vggt": {"python_executable": sys.executable, "repository_folder": str(tmp_path),
                 "checkpoint_path": str(tmp_path / "missing.pt")},
        "dap": {"python_executable": sys.executable}}}, warnings)
    assert list(environments) == ["vggt"] and "dap" in warnings[0]
    check = check_model_environment(environments["vggt"], [tmp_path / "runner.py"])
    assert not check.ok
    assert any("checkpoint" in m for m in check.messages) and any("required file" in m for m in check.messages)


def test_conda_environment_path_entries(tmp_path):
    env_root = tmp_path / "envs" / "dap"
    for sub in ("Library/bin", "Scripts"):
        (env_root / sub).mkdir(parents=True)
    (env_root / "python.exe").write_bytes(b"")
    settings = ModelEnvironmentSettings("dap", env_root / "python.exe", tmp_path, tmp_path / "m.pth", "dap")
    path = settings.extra_environment()["PATH"].split(";")
    assert path == [str(env_root), str(env_root / "Library/bin"), str(env_root / "Scripts")]
    venv = ModelEnvironmentSettings("vggt", tmp_path / "venv" / "Scripts" / "python.exe", tmp_path, tmp_path)
    assert venv.environment_folder == tmp_path / "venv"


# ── adapters against fake models ───────────────────────────────────────────

def test_panovggt_adapter_end_to_end_with_a_fake_model(tmp_path):
    environment = _environment(tmp_path, "panovggt")
    _write_script(environment.repository_folder / "panovggt_api" / "__init__.py", "")
    _write_script(environment.repository_folder / "panovggt_api" / "__main__.py", """
        import argparse, os, numpy as np
        p = argparse.ArgumentParser(); p.add_argument("--checkpoint"); p.add_argument("--input"); p.add_argument("--output")
        p.add_argument("--resolution", nargs=2, type=int); p.add_argument("--no-ply", action="store_true")
        a = p.parse_args()
        names = sorted(f for f in os.listdir(a.input) if f.endswith(".png"))[::-1]     # deliberately reversed
        h, w = a.resolution
        out = os.path.join(a.output, os.path.basename(a.input)); os.makedirs(out)
        poses = np.stack([np.eye(4, dtype=np.float32) for _ in names]); poses[:, 0, 3] = [len(n) for n in names]
        depth = np.stack([np.full((h, w), i + 1, np.float32) for i in range(len(names))])
        np.savez_compressed(os.path.join(out, "result.npz"), depth=depth, camera_poses=poses, names=np.array(names),
                            meta_json=np.array("{}"))
        print("[seq] done")
    """)
    adapter = PanoVGGTAdapter(environment)
    assert check_model_environment(environment, adapter.required_files()).ok
    names = ["insta_1", "insta_22"]
    result = run_model(adapter, ExternalToolRunner(), [_image(1036, 518)] * 2, names,
                       tmp_path / "in", tmp_path / "out")
    assert result.image_names == names
    assert result.depth.shape == (2, 518, 1036)
    assert result.depth[0, 0, 0] == 2 and result.depth[1, 0, 0] == 1           # re-ordered to our names
    assert result.camera_to_world[1, 0, 3] == len("insta_22.png")


def test_vggt_adapter_inverts_extrinsics_and_keeps_model_intrinsics(tmp_path):
    environment = _environment(tmp_path, "vggt")
    _write_script(environment.repository_folder / "tools" / "run_vggt.py", """
        import os, sys, numpy as np
        images, out = sys.argv[1], sys.argv[2]
        names = sorted(f for f in os.listdir(images) if f.endswith(".png"))
        R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float); t = np.array([1.0, 2.0, 3.0])
        extr = np.stack([np.eye(3, 4), np.hstack([R, t[:, None]])]).astype(np.float32)
        K = np.array([[400, 0, 259], [0, 400, 147], [0, 0, 1]], np.float32)
        np.savez_compressed(os.path.join(out, "prediction.npz"), names=np.array(names), extrinsic=extr,
                            intrinsic=np.stack([K, K]), intrinsic_model_pixels=np.stack([K, K]),
                            depth=np.ones((2, 294, 518), np.float32), depth_conf=np.full((2, 294, 518), 5, np.float32))
    """)
    result = run_model(VGGTAdapter(environment), ExternalToolRunner(), [_image(518, 294)] * 2,
                       ["ottica_4k_1", "ottica_4k_2"], tmp_path / "in", tmp_path / "out")
    camera_to_world = result.camera_to_world[1]
    point_in_camera = np.array([0.3, -0.2, 2.0])
    world = camera_to_world[:3, :3] @ point_in_camera + camera_to_world[:3, 3]
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
    assert np.allclose(R @ world + [1, 2, 3], point_in_camera)
    assert np.allclose(result.camera_to_world[0], np.eye(4))
    assert result.intrinsics_model[0, 0, 2] == 259 and result.confidence.shape == (2, 294, 518)


def test_dap_adapter_converts_raw_to_metres_and_collects_the_memory_warning(tmp_path, monkeypatch):
    environment = _environment(tmp_path, "dap")
    script = _write_script(tmp_path / "runners" / "run_dap.py", """
        import argparse, os, numpy as np
        p = argparse.ArgumentParser(); p.add_argument("--frames-dir"); p.add_argument("--output-dir")
        p.add_argument("--checkpoint"); p.add_argument("--input-height", type=int); p.add_argument("--fp16", action="store_true")
        a = p.parse_args(); assert a.fp16 and a.input_height == 512 and os.getcwd() == REPO
        for f in os.listdir(a.frames_dir):
            raw = np.full((512, 1024), 0.03, np.float32); raw[0, 0] = np.inf
            np.save(os.path.join(a.output_dir, f[:-4] + "_dap_raw.npy"), raw)
        print("[dap-runner] WARNING: peak reserved GPU memory 9.00 GB exceeds the 8.00 GB free at start")
    """.replace("REPO", repr(str(environment.repository_folder))))
    monkeypatch.setattr(DepthAnyPanoramasAdapter, "_script", lambda self: script)
    result = run_model(DepthAnyPanoramasAdapter(environment), ExternalToolRunner(), [_image(1024, 512)],
                       ["insta_1"], tmp_path / "in", tmp_path / "out")
    assert result.depth_kind == "radial" and result.depth_metres.shape == (1, 512, 1024)
    assert np.isclose(result.depth_metres[0, 5, 5], 3.0) and np.isnan(result.depth_metres[0, 0, 0])
    assert len(result.warnings) == 1 and "peak reserved" in result.warnings[0]


def test_video_depth_anything_adapter_whole_clip(tmp_path, monkeypatch):
    environment = _environment(tmp_path, "video_depth_anything")
    script = _write_script(tmp_path / "runners" / "run_vda.py", """
        import argparse, glob, os, numpy as np
        p = argparse.ArgumentParser(); p.add_argument("--frames-dir"); p.add_argument("--output")
        p.add_argument("--checkpoint"); p.add_argument("--encoder"); p.add_argument("--input-size", type=int)
        p.add_argument("--fp16", action="store_true")
        a = p.parse_args(); assert (a.encoder, a.input_size, a.fp16) == ("vitl", 392, True)
        frames = sorted(glob.glob(os.path.join(a.frames_dir, "*.png")))
        np.savez(a.output, depths=np.stack([np.full((720, 1280), i + 1.0, np.float32) for i in range(len(frames))]))
    """)
    monkeypatch.setattr(VideoDepthAnythingAdapter, "_script", lambda self: script)
    adapter = VideoDepthAnythingAdapter(environment)
    assert adapter.preparation_target() == FULL_RESOLUTION and adapter.is_video_model
    names = [f"{i:05d}" for i in range(3)]
    result = run_model(adapter, ExternalToolRunner(), [_image(1280, 720)] * 3, names, tmp_path / "in", tmp_path / "out")
    assert result.depth_metres.shape == (3, 720, 1280) and result.depth_metres[2, 0, 0] == 3
    with pytest.raises(ValueError, match="name order"):
        adapter.write_inputs([_image(8, 8)] * 2, ["b", "a"], tmp_path / "in2")


def test_failures_and_cancel_are_reported(tmp_path, monkeypatch):
    environment = _environment(tmp_path, "dap")
    crash = _write_script(tmp_path / "crash.py", "import sys\nprint('loading')\nsys.exit('[dap-runner] ERROR: boom')\n")
    monkeypatch.setattr(DepthAnyPanoramasAdapter, "_script", lambda self: crash)
    with pytest.raises(ModelRunError, match="boom"):
        run_model(DepthAnyPanoramasAdapter(environment), ExternalToolRunner(), [_image(8, 4)], ["a"],
                  tmp_path / "in", tmp_path / "out")
    with pytest.raises(ValueError, match="other PNGs"):           # a stale input folder is refused
        DepthAnyPanoramasAdapter(environment).write_inputs([_image(8, 4)], ["b"], tmp_path / "in")

    slow = _write_script(tmp_path / "slow.py", "import time\nprint('go', flush=True)\ntime.sleep(60)\n")
    monkeypatch.setattr(DepthAnyPanoramasAdapter, "_script", lambda self: slow)
    runner = ExternalToolRunner()
    with pytest.raises(ModelRunCancelled):
        run_model(DepthAnyPanoramasAdapter(environment), runner, [_image(8, 4)], ["a"], tmp_path / "in3",
                  tmp_path / "out3", on_output_line=lambda line: runner.cancel() if line == "go" else None)


def test_invert_world_to_camera_round_trip():
    rng = np.random.default_rng(0)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    world_to_camera = np.hstack([rotation, rng.normal(size=(3, 1))])[None]
    camera_to_world = invert_world_to_camera(world_to_camera)[0]
    full = np.vstack([world_to_camera[0], [0, 0, 0, 1]])
    assert np.allclose(camera_to_world @ full, np.eye(4))


def test_runner_kills_the_program_when_the_line_callback_fails(tmp_path):
    script = _write_script(tmp_path / "slow.py", "import time\nprint('go', flush=True)\ntime.sleep(60)\n")
    runner = ExternalToolRunner()
    seen = {}

    def failing_callback(line):
        seen["process"] = runner._process
        raise RuntimeError("callback bug")
    with pytest.raises(RuntimeError, match="callback bug"):
        runner.run([sys.executable, str(script)], tmp_path, failing_callback)
    assert seen["process"].poll() is not None
