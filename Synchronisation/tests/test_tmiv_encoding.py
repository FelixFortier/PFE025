"""Phase 4.5: the encoding chain with FAKE TMIV programs (a script that creates each program's output
files), so order, logs, failures and the geometry check are tested without TMIV."""
import json
import sys
import textwrap

import numpy as np
import pytest

import tmiv.tmiv_encoding as encoding
from tmiv.tmiv_commands import video_bitstream_path, video_data_path
from tmiv.tmiv_encoding import TmivEncodingError, TmivEncodingPipeline
from tmiv.tmiv_export import TmivExportFolder, write_qp_file
from tmiv.tmiv_tools import TmivToolPaths

FAKE = textwrap.dedent("""
    import json, sys
    from pathlib import Path
    role, args = sys.argv[1], sys.argv[2:]
    print(f"{role} running")
    if "--fail" in args:
        print("ERROR: something broke"); sys.exit(3)
    if "--json" in args:
        i = args.index("--json"); Path(args[i + 1]).parent.mkdir(parents=True, exist_ok=True)
        Path(args[i + 1]).write_text(args[i + 2])
    content = args[args.index("--bytes") + 1].encode() if "--bytes" in args else b"x" * 1000
    for path in args[args.index("--create") + 1:] if "--create" in args else []:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(content)
    if role == "encoder":
        print("Maximum luma samples per frame is 8912896")
""")
ENCODE = {"outputBitstreamPathFmt": "A{0}/{1}/RP0/TMIV_A{0}_{1}_RP0.bit",
          "outputTextureVideoDataPathFmt": "A{0}/{1}/RP0/TMIV_A{0}_{1}_RP0_tex_c{3:02}_{4}x{5}_{6}.yuv",
          "outputGeometryVideoDataPathFmt": "A{0}/{1}/RP0/TMIV_A{0}_{1}_RP0_geo_c{3:02}_{4}x{5}_{6}.yuv",
          "intraPeriod": 32, "rewriteParameterSets": False, "colorizedGeometryEnabledFlag": True}
MUX = {"outputBitstreamPathFmt": "A{0}/{1}/{2}/TMIV_A{0}_{1}_{2}.bit",
       "inputTextureVideoSubBitstreamPathFmt": "A{0}/{1}/{2}/TMIV_A{0}_{1}_{2}_tex_c{3:02}.bit",
       "inputGeometryVideoSubBitstreamPathFmt": "A{0}/{1}/{2}/TMIV_A{0}_{1}_{2}_geo_c{3:02}.bit"}
DECODE = {"outputViewportTexturePathFmt": "A{0}/{1}/{2}/A{0}_{1}_{2}_{4}_tex_{5}x{6}_{7}.yuv"}
TEX = {"vuh_unit_type": 4, "ai_attribute_type_id": 0, "vuh_atlas_id": 0, "frame_size": [64, 32], "bit_depth": 10}
GEO = {"vuh_unit_type": 3, "vuh_atlas_id": 0, "frame_size": [32, 16], "bit_depth": 10}


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    folder = TmivExportFolder(tmp_path)
    for name, config in (("encode", ENCODE), ("mux", MUX), ("decode", DECODE)):
        folder.write_json(folder.config_path(name), config)
    folder.write_json(folder.sequence_path(), {"cameras": [{"Name": "cam", "Resolution": [16, 8]}]})
    texture = np.random.default_rng(0).integers(0, 255, 16 * 8 * 3 // 2, dtype=np.uint8)
    folder.texture_path("cam", 16, 8).parent.mkdir(parents=True)
    texture.tofile(str(folder.texture_path("cam", 16, 8)))
    write_qp_file(folder.qp_path())
    folder.write_json(folder.export_json_path(), {"frames": 23, "fps": 2})
    script = tmp_path / "fake.py"
    script.write_text(FAKE, encoding="utf-8")
    state = {"atlases": [TEX, GEO], "calls": [], "fail": None}
    tools = TmivToolPaths(None, None, None, None, None)

    def fake(role, creates, extra=()):
        state["calls"].append(role)
        return [sys.executable, str(script), role, *extra, *(["--fail"] if state["fail"] == role else []),
                "--create", *map(str, creates)]

    def fake_encoder(tools_, folder_, frames, threads, start_frame=0, **_):
        state.setdefault("ranges", []).append((start_frame, frames))
        info = folder_.vsb_info_path(ENCODE, frames)
        data = [video_data_path(folder_, ENCODE, frames, v) for v in state["atlases"]]
        return fake("encoder", [folder_.bitstream_path(ENCODE, frames, "RP0"), *data],
                    ["--json", str(info), json.dumps(state["atlases"])])

    def fake_vvenc(tools_, folder_, encode, mux, vsb, qp, rate, frames, fps, threads, preset=None, recon=True):
        state.setdefault("recon", set()).add(recon)
        state.setdefault("qps", []).append(qp)
        return fake("vvenc", [video_bitstream_path(folder_, mux, frames, rate, vsb)], ["-b", "x"])

    def fake_decoder(tools_, folder_, frames, rate, view, threads, output_frames=None):
        render = folder_.path / DECODE["outputViewportTexturePathFmt"].format(frames, "T01", rate, 0, view, 16, 8, "yuv420p")
        state["render"] = render
        return fake("decoder", [render])

    monkeypatch.setattr(encoding, "encoder_command", fake_encoder)
    monkeypatch.setattr(encoding, "vvenc_command", fake_vvenc)
    monkeypatch.setattr(encoding, "multiplexer_command",
                        lambda t, f, frames, rate, threads: fake("mux", [f.bitstream_path(MUX, frames, rate)],
                                                                 ["--bytes", f"H{f.path.name}"]))
    monkeypatch.setattr(encoding, "decoder_command", fake_decoder)
    return TmivEncodingPipeline(folder, tools), state, folder, texture


class Progress:
    def __init__(self):
        self.lines = []

    def __call__(self, pct, msg):
        pass

    def log(self, line):
        self.lines.append(line)


def test_smoke_test_runs_the_chain_in_order_with_logs(pipeline):
    pipe, state, folder, texture = pipeline
    original = pipe._check_psnr
    pipe._check_psnr = lambda frames, rate, view: (state["render"].write_bytes(texture.tobytes()),
                                                  original(frames, rate, view))[1]
    result = pipe.run_smoke_test(Progress(), check_view="cam")
    assert state["calls"] == ["encoder", "vvenc", "vvenc", "mux", "decoder"]
    assert state["qps"] == [26, 7]                                   # texture RP1, geometry RP1
    assert result.frames == 8 and result.bitstream.parts[-3:] == ("T01", "RP1", "TMIV_A8_T01_RP1.bit")
    assert result.kbps == pytest.approx(8e-3 * result.bitstream_bytes * 2 / 8) and result.check_psnr_db > 100
    assert any("Maximum luma samples" in w for w in result.warnings)
    assert folder.bitstream_path(ENCODE, 8, "RP0").with_suffix(".log").read_text().count("encoder running") == 1


def test_no_geometry_atlas_and_a_failing_program_are_clear_errors(pipeline):
    pipe, state, folder, _ = pipeline
    state["atlases"] = [TEX]
    with pytest.raises(TmivEncodingError, match="no geometry atlas"):
        pipe.run(Progress(), frames=8)
    state["atlases"], state["fail"] = [TEX, GEO], "mux"
    with pytest.raises(TmivEncodingError, match=r"TmivMultiplexer failed \(exit 3\): ERROR: something broke"):
        pipe.run(Progress(), frames=8)


def test_needs_a_complete_export(tmp_path):
    with pytest.raises(TmivEncodingError, match="export.json"):
        TmivEncodingPipeline(TmivExportFolder(tmp_path), TmivToolPaths(None, None, None, None, None))


def test_fast_mode_chunks_join_and_checks_the_first_chunk(pipeline):
    from tmiv.tmiv_encoding import chunk_ranges, encoder_workers
    pipe, state, folder, _ = pipeline
    assert chunk_ranges(23, 8) == [(0, 8), (8, 8), (16, 7)]
    assert encoder_workers(28, 32, 7.37e6, 16, 36.0) == 8                 # memory-bound: 3.55 GB each
    assert encoder_workers(2, 32, 7.37e6, 16, 36.0) == 2 and encoder_workers(28, 32, 7.37e6, 16, 1.0) == 1
    result = pipe.run_fast(Progress(), chunk_frames=8, check_view="cam")
    assert sorted(state["ranges"]) == [(0, 8), (8, 8), (16, 7)]
    assert state["calls"].count("encoder") == 3 and state["calls"].count("vvenc") == 6
    assert state["calls"].count("mux") == 3 and state["calls"].count("decoder") == 1
    assert result.bitstream.read_bytes() == b"Hc000c001c002"                  # later headers dropped
    assert result.mode == "fast" and result.chunks == 3 and result.frames == 23
    assert result.bitstream.parts[-4:] == ("A23", "T01", "RP1", "TMIV_A23_T01_RP1.bit")
    assert not list((folder.path / "chunks").rglob("*RP0_tex*.yuv"))         # raw atlases deleted
    assert state["render"].parent.parts[-4] == "c000"                        # check on the first chunk
    assert state["recon"] == {False}                                         # no rec.yuv
