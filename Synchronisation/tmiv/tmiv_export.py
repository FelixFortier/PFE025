"""tmiv_export.py – block 5 files: <recording>/tmiv_export/ and the TMIV configs.

Layout (paths inside the folder follow TMIV's CTC formats, so TMIV finds them with
inputDirectory = outputDirectory = configDirectory = this folder):
  sequences/T01.json                              camera parameters (5.2, 5.5)
  T01/<camera>_texture_<W>x<H>_yuv420p.yuv        5.3
  T01/<camera>_depth_<W>x<H>_yuv420p16le.yuv      5.4
  tmiv_encode.json, tmiv_mux.json, tmiv_decode.json, qp.csv
  A<frames>/T01/RP0/…                             encoder output (atlases, bitstream, vsb info json)
  A<frames>/T01/RP<n>/…                           video sub-bitstreams and the muxed bitstream
  export.json                                     what was exported, near per camera, warnings
Configs come from the TMIV build's CTC templates (miv_main_anchor A_1 / A_3 / A_4); only the
sequence path formats change (ours: sequences/{1}.json, read relative to configDirectory).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

CONTENT_ID = "T01"
EXPORT_FOLDER_NAME = "tmiv_export"
TEMPLATE_FOLDER = Path("ctc") / "miv_main_anchor"
# CTC A01 (ClassroomVideo, ERP): texture and geometry QPs per rate point. Geometry needs far lower QPs.
DEFAULT_QPS = {"tex": [26, 30, 38, 51], "geo": [7, 10, 16, 27]}
ENCODING_MODES = ("fast", "reference")
# Fast mode (speed study 2026-12-11, docs/pipeline_plan.md): whole views, no pruning, no patch-margin
# filter, atlases sized to the views. Same 8 frames: encoder 179 → 58 s, VVenC 46 → 3 s, −0.2 dB.
FAST_SETTINGS = {"PrunerMethod": "NoPruner", "NoPruner": {}, "ViewOptimizerMethod": "NoViewOptimizer",
                 "NoViewOptimizer": {}, "patchMarginEnabledFlag": False, "informationPruning": False}
FAST_UNUSED = ("HierarchicalPruner", "ServerSideInpainter")       # removed: TMIV warns about unused keys


class TmivExportFolder:
    def __init__(self, recording_folder: Path):
        self.path = (Path(recording_folder) / EXPORT_FOLDER_NAME).resolve()

    @property
    def input_dir(self) -> Path:
        """Where TMIV reads the source videos (a chunk folder points at its export)."""
        return self.path

    @property
    def config_dir(self) -> Path:
        """Where TMIV reads sequences/T01.json (configDirectory)."""
        return self.path

    def texture_path(self, camera_id: str, width: int, height: int) -> Path:
        return self.path / CONTENT_ID / f"{camera_id}_texture_{width}x{height}_yuv420p.yuv"

    def depth_path(self, camera_id: str, width: int, height: int) -> Path:
        return self.path / CONTENT_ID / f"{camera_id}_depth_{width}x{height}_yuv420p16le.yuv"

    def sequence_path(self) -> Path:
        return self.path / "sequences" / f"{CONTENT_ID}.json"

    def config_path(self, name: str) -> Path:
        """name: encode | mux | decode."""
        return self.path / f"tmiv_{name}.json"

    def qp_path(self) -> Path:
        return self.path / "qp.csv"

    def export_json_path(self) -> Path:
        return self.path / "export.json"

    def bitstream_path(self, config: dict, frame_count: int, rate_id: str) -> Path:
        """The MIV bitstream of a rate point (RP0: the encoder's; RPn: the multiplexer's)."""
        return self.path / config["outputBitstreamPathFmt"].format(frame_count, CONTENT_ID, rate_id)

    def vsb_info_path(self, encode_config: dict, frame_count: int) -> Path:
        """The encoder's list of video sub-bitstreams (TMIV writes it next to the RP0 bitstream)."""
        return self.bitstream_path(encode_config, frame_count, "RP0").with_suffix(".json")

    def write_json(self, path: Path, data: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_export(self) -> dict:
        path = self.export_json_path()
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


class TmivConfigTemplates:
    def __init__(self, config_folder: Path):
        """config_folder: <TMIV install>/share/config (TmivToolPaths.config_folder)."""
        self.folder = Path(config_folder) / TEMPLATE_FOLDER

    def _load(self, name: str) -> dict:
        return json.loads((self.folder / name).read_text(encoding="utf-8"))

    def encode(self) -> dict:
        config = self._load("A_1_TMIV_encode.json")
        config["inputSequenceConfigPathFmt"] = "sequences/{1}.json"
        # Our cameras are 8-bit: with chroma scaling on, TmivDecoder returns the colour planes 4× too
        # small (U/V ≈ 32 instead of 128: a green picture), measured 2026-12-11. Off: U/V PSNR 48.5 dB.
        config["chromaScaleEnabledFlag"] = False
        return config

    def mux(self) -> dict:
        return self._load("A_3_TMIV_mux.json")

    def decode(self) -> dict:
        config = self._load("A_4_TMIV_decode.json")
        config["inputViewportParamsPathFmt"] = "sequences/{1}.json"
        config["inputPoseTracePathFmt"] = "pose_traces/{1}{3}.csv"
        return config


def fit_atlas_sizes(view_sizes: list[tuple[int, int]], block_size: int, max_atlases: int,
                    max_luma_picture_size: int) -> list[list[int]] | None:
    """Atlas sizes holding every view whole: views stacked (tallest first) on the least-filled atlas,
    width = widest view, height = the tallest stack, both rounded up to the block size, + one spare
    block row (TMIV's packer needs a little room: 1920×2496 works for our rig, the exact stack does
    not). None when that is bigger than the level allows (then the views need pruning)."""
    if not view_sizes:
        return None
    up = lambda v: -(-int(v) // block_size) * block_size
    width = up(max(w for w, _ in view_sizes))
    stacks = [0] * max_atlases
    for _, height in sorted(view_sizes, key=lambda s: -s[1]):
        stacks[stacks.index(min(stacks))] += height
    used = [h for h in stacks if h > 0]
    height = up(max(used)) + block_size
    if width * height > max_luma_picture_size:
        return None
    return [[width, height] for _ in used]


def fast_encode_config(reference: dict, cameras: list[dict]) -> tuple[dict, list[str]]:
    """The fast-mode encoder config, or the reference one (+ a warning) when the views do not fit
    whole in the atlases the level allows (e.g. full-resolution Instas)."""
    sizes = fit_atlas_sizes([tuple(c["Resolution"]) for c in cameras], int(reference["blockSize"]),
                            int(reference["maxAtlases"]), int(reference["maxLumaPictureSize"]))
    if sizes is None:
        return reference, ["fast encoding needs the views to fit whole in the atlases (lower the Insta "
                           "resolution): using the reference (pruning, much slower) settings"]
    config = {k: v for k, v in reference.items() if k not in FAST_UNUSED}
    config.update(FAST_SETTINGS)
    config["overrideAtlasFrameSizes"] = sizes
    return config, []


def check_encoder_limits(encode_config: dict, cameras: list[dict]) -> list[str]:
    """Warnings when the views look too large for the configured level (the encoder prunes, so
    the total is only a hint; one view must fit in an atlas)."""
    limit = int(encode_config["maxLumaPictureSize"])
    atlases = int(encode_config["maxAtlases"])
    sizes = {c["Name"]: c["Resolution"][0] * c["Resolution"][1] for c in cameras}
    warnings = [f"{name}: {size} luma samples, more than one atlas holds ({limit}): raise the level"
                for name, size in sizes.items() if size > limit]
    total = sum(sizes.values())
    if total > atlases * limit:
        warnings.append(f"all views together are {total / 1e6:.1f} M luma samples for {atlases} atlases of "
                        f"{limit / 1e6:.1f} M: the encoder must prune {100 * (1 - atlases * limit / total):.0f} % "
                        "or more (normal for overlapping cameras; check its 'Maximum luma samples' line)")
    return warnings


def write_qp_file(path: Path, qps: dict[str, list[int]] | None = None) -> None:
    """CTC QP table (encode.py format): content_id, component_id, rates, RP1..RP4."""
    qps = qps or DEFAULT_QPS
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["content_id", "component_id", "rates", "RP1", "RP2", "RP3", "RP4"])
        for component, values in qps.items():
            writer.writerow([CONTENT_ID, component, "", *values])


def read_qp_file(path: Path) -> dict[str, dict[str, int]]:
    with open(path, newline="", encoding="utf-8") as stream:
        return {row["component_id"]: {k: int(v) for k, v in row.items() if k.startswith("RP")}
                for row in csv.DictReader(stream) if row["content_id"] == CONTENT_ID}
