"""Phase 4.4: export folder, configs, QPs, command lines (U24: compared with TMIV's own encode.py)
and TmivExportStep.run_all on the synthetic recording. Needs the TMIV build of config.json
(templates, encode.py); skipped where it is missing."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from recording_files.recording_folder import RecordingFolder
from synthetic_recording import settings
from tmiv.tmiv_commands import (encoder_command, multiplexer_command, read_vsb_info, vvenc_command)
from tmiv.tmiv_export import (CONTENT_ID, TmivConfigTemplates, TmivExportFolder, check_encoder_limits, read_qp_file,
                              write_qp_file)
from tmiv.tmiv_tools import TmivToolPaths

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text(encoding="utf-8"))
TOOLS = TmivToolPaths.from_config(CONFIG)
needs_tmiv = pytest.mark.skipif(TOOLS.missing() != [], reason="TMIV build of config.json not found")
FRAMES, FPS, THREADS = 23, 2, 8
VSB = [{"vuh_unit_type": 4, "ai_attribute_type_id": 0, "vuh_atlas_id": 0, "frame_size": [4096, 2176], "bit_depth": 10},
       {"vuh_unit_type": 3, "vuh_atlas_id": 0, "frame_size": [2048, 1088], "bit_depth": 10},
       {"vuh_unit_type": 4, "ai_attribute_type_id": 0, "vuh_atlas_id": 1, "frame_size": [4096, 2176], "bit_depth": 10}]


def export_folder(tmp_path) -> tuple[TmivExportFolder, dict, dict]:
    folder = TmivExportFolder(tmp_path)
    templates = TmivConfigTemplates(TOOLS.config_folder)
    encode, mux = templates.encode(), templates.mux()
    folder.write_json(folder.config_path("encode"), encode)
    folder.write_json(folder.config_path("mux"), mux)
    folder.write_json(folder.config_path("decode"), templates.decode())
    folder.write_json(folder.sequence_path(), {"Fps": FPS})
    folder.write_json(folder.vsb_info_path(encode, FRAMES), VSB)
    write_qp_file(folder.qp_path())
    return folder, encode, mux


@needs_tmiv
def test_u24_our_commands_equal_tmivs_encode_py(tmp_path):
    folder, encode, mux = export_folder(tmp_path)
    spec = importlib.util.spec_from_file_location("tmiv_encode_py", TOOLS.bin_folder / "encode.py")
    encode_py = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encode_py)
    theirs = []
    runner = encode_py.MivVvencEncoder(
        input_dir=folder.path, config_dir=folder.path, output_dir=folder.path, content_id=CONTENT_ID,
        frame_count=FRAMES, encoder_config_file=folder.config_path("encode"), rate_id=["RP0", "RP1"],
        video_encoder_id="VVenC", multiplexer_config_file=folder.config_path("mux"),
        video_encoder_config_file=TOOLS.config_folder / "vvenc" / "randomaccess_medium.cfg",
        qp_file=folder.qp_path(), thread_count=THREADS, verbosity="info")
    runner.run_subprocess = lambda args, log_file=None: theirs.append([str(a) for a in args])
    runner.run()
    theirs = [[Path(c[0]).stem] + c[1:] for c in theirs if Path(c[0]).stem not in ("TmivParser", "TmivBitrateReport")]

    qps = read_qp_file(folder.qp_path())
    ours = [encoder_command(TOOLS, folder, FRAMES, THREADS)]
    ours += [vvenc_command(TOOLS, folder, encode, mux, vsb, qps["tex" if vsb["vuh_unit_type"] == 4 else "geo"]["RP1"],
                           "RP1", FRAMES, FPS, THREADS) for vsb in read_vsb_info(folder, encode, FRAMES)]
    ours += [multiplexer_command(TOOLS, folder, FRAMES, "RP1", THREADS)]
    ours = [[Path(c[0]).stem] + c[1:] for c in ours]
    assert len(ours) == len(theirs) == 5
    for mine, reference in zip(ours, theirs):
        assert mine == reference, f"\nours  {mine}\ntheirs {reference}"
    geometry = ours[2]
    assert geometry[geometry.index("-q") + 1] == "7" and "--VideoFullRange" in geometry and "--CbQpOffset" in geometry


@needs_tmiv
def test_templates_qps_and_limits(tmp_path):
    folder, encode, _ = export_folder(tmp_path)
    assert encode["inputSequenceConfigPathFmt"] == "sequences/{1}.json" and encode["haveGeometryVideo"]
    assert encode["inputTexturePathFmt"] == "{1}/{3}_texture_{4}x{5}_{6}.yuv"           # = TmivExportFolder names
    assert folder.texture_path("cam", 64, 32).relative_to(folder.path).as_posix() == \
        encode["inputTexturePathFmt"].format(0, CONTENT_ID, 0, "cam", 64, 32, "yuv420p")
    assert read_qp_file(folder.qp_path()) == {"tex": {"RP1": 26, "RP2": 30, "RP3": 38, "RP4": 51},
                                              "geo": {"RP1": 7, "RP2": 10, "RP3": 16, "RP4": 27}}
    rig_views = [{"Name": f"insta{i}", "Resolution": [3840, 1920]} for i in range(3)] + \
                [{"Name": f"ottica{i}", "Resolution": [1280, 720]} for i in range(2)]
    warnings = check_encoder_limits(encode, rig_views)
    assert len(warnings) == 1 and "must prune 26 %" in warnings[0], warnings
    assert "raise the level" in check_encoder_limits(encode, [{"Name": "big", "Resolution": [4096, 4096]}])[0]
    with pytest.raises(ValueError, match="RP0"):
        multiplexer_command(TOOLS, folder, FRAMES, "RP0", THREADS)


@needs_tmiv
def test_run_all_on_the_synthetic_recording(tmp_path, monkeypatch):
    from test_depth_report import test_u18_u19_whole_block_with_fake_models
    from tmiv.tmiv_export_step import TmivExportStep
    test_u18_u19_whole_block_with_fake_models(tmp_path, monkeypatch)            # depth/ for insta_1, insta_2
    step = TmivExportStep(RecordingFolder(tmp_path / "rec"), settings(), TOOLS, scales={"insta_2": 0.5})
    export = step.run_all(lambda pct, msg: None)
    frames = step.timeline.tick_count
    assert export["cameras"] == ["insta_1", "insta_2"] and export["frames"] == frames
    sequence = json.loads(step.folder.sequence_path().read_text(encoding="utf-8"))
    assert [c["Name"] for c in sequence["cameras"]] == ["insta_1", "insta_2"]
    assert all(c["Projection"] == "Equirectangular" and c["Depth_range"][1] == "inf" for c in sequence["cameras"])
    assert [c["Resolution"] for c in sequence["cameras"]] == [[64, 32], [32, 16]]
    for camera_id, (w, h) in (("insta_1", (64, 32)), ("insta_2", (32, 16))):
        assert step.folder.texture_path(camera_id, w, h).stat().st_size == frames * w * h * 3 // 2
        assert step.folder.depth_path(camera_id, w, h).stat().st_size == frames * w * h * 3
        levels = np.fromfile(str(step.folder.depth_path(camera_id, w, h)), "<u2", count=w * h)
        near = export["near_m"][camera_id]
        assert np.median(65535 * near / levels[levels > 0]) == pytest.approx(1.6, rel=0.02)   # the fitted metres
    for name in ("encode", "mux", "decode"):
        assert step.folder.config_path(name).is_file()
    assert step.folder.load_export()["files"]["insta_1"]["texture"]["turned"] is False
    assert export["scales"] == {"insta_1": 1.0, "insta_2": 0.5}


def test_fast_config_fits_whole_views_or_falls_back():
    from tmiv.tmiv_export import fast_encode_config, fit_atlas_sizes
    half = [(1920, 960)] * 3 + [(1280, 720)] * 2
    assert fit_atlas_sizes(half, 64, 2, 8912896) == [[1920, 2496], [1920, 2496]]      # tested with TmivEncoder
    assert fit_atlas_sizes([(3840, 1920)] * 3 + [(1280, 720)] * 2, 64, 2, 8912896) is None
    reference = {"blockSize": 64, "maxAtlases": 2, "maxLumaPictureSize": 8912896, "PrunerMethod": "HierarchicalPruner",
                 "HierarchicalPruner": {}, "ServerSideInpainter": {}, "ViewOptimizerMethod": "ServerSideInpainter",
                 "patchMarginEnabledFlag": True, "intraPeriod": 32}
    cameras = [{"Resolution": list(s)} for s in half]
    fast, warnings = fast_encode_config(reference, cameras)
    assert warnings == [] and fast["PrunerMethod"] == "NoPruner" and fast["ViewOptimizerMethod"] == "NoViewOptimizer"
    assert not fast["patchMarginEnabledFlag"] and "HierarchicalPruner" not in fast and fast["intraPeriod"] == 32
    slow, warnings = fast_encode_config(reference, [{"Resolution": [3840, 1920]}] * 3)
    assert slow is reference and "lower the Insta resolution" in warnings[0]


@needs_tmiv
def test_vvenc_tick_rate_follows_odd_frame_rates(tmp_path):
    folder, encode, mux = export_folder(tmp_path)
    ticks = lambda fps: (c := vvenc_command(TOOLS, folder, encode, mux, VSB[0], 26, "RP1", 8, fps, 4)) and (
        c[c.index("--TicksPerSecond") + 1] if "--TicksPerSecond" in c else None)
    assert ticks(30) is None and ticks(25) is None and ticks(2) is None      # 90 000 divisible: as encode.py
    assert ticks(21) == "90006" and ticks(7) == "89999"


@needs_tmiv
def test_chroma_scaling_off_for_8_bit_sources():
    assert TmivConfigTemplates(TOOLS.config_folder).encode()["chromaScaleEnabledFlag"] is False
