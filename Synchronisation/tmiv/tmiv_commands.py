"""tmiv_commands.py – the command lines of the TMIV encoding chain, as TMIV's own encode.py builds
them (VVenC flavour), with absolute paths. Checked against encode.py itself in the tests.

encoder → (per video sub-bitstream listed in the encoder's vsb info json) vvencFFapp → multiplexer
(rate point RPn ≠ RP0) → decoder (renders a source view, check).
"""
from __future__ import annotations

import json
from pathlib import Path

from tmiv.tmiv_export import CONTENT_ID, TmivExportFolder
from tmiv.tmiv_tools import TmivToolPaths

V3C_GVD, V3C_AVD, V3C_OVD, V3C_PVD = 3, 4, 2, 5
ATTR_TEXTURE, ATTR_TRANSPARENCY = 0, 2
VVENC_PRESET = "randomaccess_medium.cfg"
VVENC_TICKS = 90000


def component_of(vsb_info: dict) -> str:
    """tex | geo | occ | tra | pac (encode.py component_id)."""
    if "vuh_unit_type" in vsb_info:
        unit, attribute = vsb_info["vuh_unit_type"], vsb_info.get("ai_attribute_type_id")
    else:
        unit, attribute = vsb_info["unit_type"], vsb_info.get("attr_type_id")
    if unit == V3C_AVD:
        return {ATTR_TEXTURE: "tex", ATTR_TRANSPARENCY: "tra"}[attribute]
    return {V3C_OVD: "occ", V3C_GVD: "geo", V3C_PVD: "pac"}[unit]


def video_format(vsb_info: dict) -> str:
    bits = vsb_info["bit_depth"]
    return "yuv420p" if bits == 8 else (f"yuv420p{bits}" if bits < 8 else f"yuv420p{bits}le")


def read_vsb_info(folder: TmivExportFolder, encode_config: dict, frame_count: int) -> list[dict]:
    return json.loads(folder.vsb_info_path(encode_config, frame_count).read_text(encoding="utf-8"))


def _common(folder: TmivExportFolder, threads: int, verbosity: str, input_dir: Path | None = None) -> list[str]:
    return ["-p", "inputDirectory", str(input_dir or folder.path), "-p", "outputDirectory", str(folder.path),
            "-j", str(threads), "-V", verbosity]


def encoder_command(tools: TmivToolPaths, folder: TmivExportFolder, frame_count: int, threads: int,
                    start_frame: int = 0, verbosity: str = "info") -> list[str]:
    return ([str(tools.encoder), "-c", str(folder.config_path("encode"))]
            + _common(folder, threads, verbosity, folder.input_dir)
            + ["-s", CONTENT_ID, "-n", str(frame_count), "-f", str(start_frame),
               "-p", "configDirectory", str(folder.config_dir)])


def video_data_path(folder: TmivExportFolder, encode_config: dict, frame_count: int, vsb_info: dict) -> Path:
    key = {"geo": "outputGeometryVideoDataPathFmt", "tex": "outputTextureVideoDataPathFmt",
           "occ": "outputOccupancyVideoDataPathFmt", "tra": "outputTransparencyVideoDataPathFmt",
           "pac": "outputPackedVideoDataPathFmt"}[component_of(vsb_info)]
    return folder.path / encode_config[key].format(frame_count, CONTENT_ID, "RP0", vsb_info["vuh_atlas_id"],
                                                   *vsb_info["frame_size"], video_format(vsb_info))


def video_bitstream_path(folder: TmivExportFolder, mux_config: dict, frame_count: int, rate_id: str,
                         vsb_info: dict) -> Path:
    key = {"geo": "inputGeometryVideoSubBitstreamPathFmt", "tex": "inputTextureVideoSubBitstreamPathFmt",
           "occ": "inputOccupancyVideoSubBitstreamPathFmt", "tra": "inputTransparencyVideoSubBitstreamPathFmt",
           "pac": "inputPackedVideoSubBitstreamPathFmt"}[component_of(vsb_info)]
    return folder.path / mux_config[key].format(frame_count, CONTENT_ID, rate_id, vsb_info["vuh_atlas_id"])


def vvenc_command(tools: TmivToolPaths, folder: TmivExportFolder, encode_config: dict, mux_config: dict,
                  vsb_info: dict, qp: int, rate_id: str, frame_count: int, fps: int, threads: int,
                  preset: str = VVENC_PRESET, recon: bool = True) -> list[str]:
    """recon=False: no reconstruction file (TMIV's VVenC presets write a debug `rec.yuv` into the
    working folder; with several VVenC at once they overwrite each other's). preset: randomaccess_medium.cfg (CTC, reference mode) or randomaccess_faster.cfg (fast mode:
    7× faster, −0.4 dB, +5 % bits on our atlases)."""
    width, height = vsb_info["frame_size"]
    bits = vsb_info["bit_depth"]
    command = [str(tools.vvenc_ff), "--Threads", str(threads), "-c", str(tools.config_folder / "vvenc" / preset),
               "-i", str(video_data_path(folder, encode_config, frame_count, vsb_info)),
               "-b", str(video_bitstream_path(folder, mux_config, frame_count, rate_id, vsb_info)),
               "-q", str(qp), "-f", str(frame_count), "-fr", str(fps), "-s", f"{width}x{height}",
               "--SEIDecodedPictureHash", "1", "--POC0IDR", "1",
               "--ReWriteParamSets", str(int(encode_config["rewriteParameterSets"])),
               "--InputBitDepth", str(bits), "--OutputBitDepth", str(bits)]
    if not recon:
        command += ["-o", ""]
    if VVENC_TICKS % int(fps):
        # VVenC's clock runs at 90 000 ticks/s and refuses a frame rate that does not divide it
        # (e.g. a 21 fps clip): use the nearest multiple of the frame rate instead.
        command += ["--TicksPerSecond", str(int(fps) * round(VVENC_TICKS / int(fps)))]
    intra_period = encode_config["intraPeriod"]
    if intra_period != _cfg_value(tools.config_folder / "vvenc" / preset, "IntraPeriod"):
        command += ["--IntraPeriod", str(intra_period), "--GOPSize", str(intra_period)]
    component = component_of(vsb_info)
    if component != "tex":
        command += ["--VuiParametersPresent", "1", "--VideoFullRange", "1", "--TransferCharacteristics", "linear"]
    if component == "geo" and encode_config.get("colorizedGeometryEnabledFlag"):
        command += ["--CbQpOffset", "6", "--CrQpOffset", "6"]
    return command


def _cfg_value(path: Path, key: str):
    """A value of a VVenC .cfg file (encode.py read_parameter_from_cfg_file), None when absent."""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0]
        if ":" in line and line.split(":")[0].strip() == key:
            value = line.split(":", 1)[1].strip()
            return int(value) if value.lstrip("-").isdigit() else value
    return None


def multiplexer_command(tools: TmivToolPaths, folder: TmivExportFolder, frame_count: int, rate_id: str,
                        threads: int, verbosity: str = "info") -> list[str]:
    if rate_id == "RP0":
        raise ValueError("the multiplexer refuses RP0 (its output would overwrite its input)")
    return ([str(tools.multiplexer), "-c", str(folder.config_path("mux"))] + _common(folder, threads, verbosity)
            + ["-s", CONTENT_ID, "-n", str(frame_count), "-r", rate_id])


def decoder_command(tools: TmivToolPaths, folder: TmivExportFolder, frame_count: int, rate_id: str,
                    view: str, threads: int, output_frames: int | None = None, verbosity: str = "info") -> list[str]:
    """Decodes the muxed bitstream and renders source view `view` (its parameters from T01.json)."""
    return ([str(tools.decoder), "-c", str(folder.config_path("decode"))] + _common(folder, threads, verbosity)
            + ["-p", "configDirectory", str(folder.config_dir), "-s", CONTENT_ID, "-n", str(frame_count),
               "-N", str(output_frames or frame_count), "-r", rate_id, "-v", view])
