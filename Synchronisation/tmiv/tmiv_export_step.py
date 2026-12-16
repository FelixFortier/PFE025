"""tmiv_export_step.py – block 5 orchestrator (5.1–5.5): depth/ + the recording → tmiv_export/.

run_all: cameras with final depth → near per camera → camera parameters + sequence json → texture
and depth videos (frame by frame) → configs + QP table → export.json (written last: the export
is complete when it exists). Encoding is TmivEncodingPipeline (4.5).
"""
from __future__ import annotations

import datetime
import shutil
import time

from depth.depth_folder import DepthFolder
from intrinsics.intrinsics_profile import load_lens_profile
from recording_files.recording_folder import RecordingFolder
from shared.camera_settings import CameraSettings
from shared.image_preparation import CameraImagePreparer, load_static_mask
from tmiv.tmiv_conventions import build_sequence_config, build_tmiv_camera, choose_near, scaled_size
from tmiv.tmiv_depth import DepthUpsampler, write_depth_video
from tmiv.tmiv_export import (CONTENT_ID, ENCODING_MODES, TmivConfigTemplates, TmivExportFolder,
                              check_encoder_limits, fast_encode_config, write_qp_file)
from tmiv.tmiv_textures import write_texture_video
from tmiv.tmiv_tools import TmivToolPaths

DISK_MARGIN = 1.10


class TmivExportStep:
    def __init__(self, recording: RecordingFolder, settings: dict[str, CameraSettings], tools: TmivToolPaths,
                 camera_ids: list[str] | None = None, scales: dict[str, float] | None = None,
                 encoding: str = "fast"):
        """scales: per camera 1.0 (full), 0.5 (half) or 0.25 (quarter) resolution; missing → full."""
        self.recording, self.settings, self.tools = recording, settings, tools
        self.depth = DepthFolder(recording.path)
        self.folder = TmivExportFolder(recording.path)
        self.rig = self.depth.load_rig()
        self.timeline = self.depth.load_timeline()
        done = [c.camera_id for c in self.rig.cameras if self.depth.has_final(c.camera_id)]
        self.camera_ids = [c for c in (camera_ids or done) if c in done]     # only narrowed (5.1.2)
        if encoding not in ENCODING_MODES:
            raise ValueError(f"encoding {encoding!r} not in {ENCODING_MODES}")
        self.encoding = encoding
        self.scales = {c: float((scales or {}).get(c, 1.0)) for c in self.camera_ids}
        for camera_id, scale in self.scales.items():
            scaled_size(self.rig.entry(camera_id).texture_resolution, scale)    # refuses other values now
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def needed_bytes(self) -> int:
        total = 0
        for camera_id in self.camera_ids:
            width, height = scaled_size(self.rig.entry(camera_id).texture_resolution, self.scales[camera_id])
            total += self.timeline.tick_count * width * height * 4.5    # texture 1.5 B + depth 3 B per pixel
        return int(total)

    def choose_near_per_camera(self) -> dict[str, float]:
        near = {}
        for camera_id in self.camera_ids:
            depth, valid = self.depth.open_final(camera_id)
            near[camera_id] = choose_near(depth, valid)
            del depth, valid
        return near

    def run_all(self, progress) -> dict:
        started = time.time()
        warnings = list(self.depth.load_fits().get("_summary", {}).get("warnings", []))
        free = shutil.disk_usage(self.folder.path.parent).free
        if self.needed_bytes() * DISK_MARGIN > free:
            raise RuntimeError(f"not enough disk space: the export needs ~{self.needed_bytes() / 1e9:.0f} GB, "
                               f"{free / 1e9:.0f} GB free")
        self.folder.export_json_path().unlink(missing_ok=True)                  # not complete until rewritten
        near = self.choose_near_per_camera()
        cameras = []
        for camera_id in self.camera_ids:
            camera, camera_warnings = build_tmiv_camera(self.rig.entry(camera_id), near[camera_id], self.scales[camera_id])
            cameras.append(camera)
            warnings += camera_warnings
        sequence = build_sequence_config(cameras, self.timeline.fps, self.timeline.tick_count, CONTENT_ID)
        self.folder.write_json(self.folder.sequence_path(), sequence)

        files = {}
        for n, camera_id in enumerate(self.camera_ids):
            report = lambda pct, msg, n=n, c=camera_id: progress(int(100 * (n + pct / 100) / len(self.camera_ids)),
                                                                f"{c}: {msg}")
            files[camera_id] = self._write_camera(camera_id, near[camera_id], report)
            warnings += [f"{camera_id}: {w}" for w in files[camera_id].pop("warnings")]

        templates = TmivConfigTemplates(self.tools.config_folder)
        encoding, config_warnings = self.write_configs(templates, cameras)
        warnings += config_warnings

        export = {"created": datetime.datetime.now().isoformat(timespec="seconds"),
                  "recording": str(self.recording.path.resolve()), "rig_session": self.rig.session_id,
                  "content_id": CONTENT_ID, "fps": self.timeline.fps, "frames": self.timeline.tick_count,
                  "clip_s": self.timeline.report.get("clip_s"), "cameras": self.camera_ids,
                  "near_m": near, "scales": self.scales, "encoding": encoding, "files": files, "tmiv_bin": str(self.tools.bin_folder),
                  "templates": str(templates.folder), "warnings": warnings,
                  "seconds": round(time.time() - started, 1)}
        self.folder.write_json(self.folder.export_json_path(), export)
        progress(100, "export written")
        return export

    def write_configs(self, templates: TmivConfigTemplates, cameras: list[dict]) -> tuple[str, list[str]]:
        """Encoder / mux / decoder configs + QP table; returns the encoding mode used and warnings."""
        encode, warnings = templates.encode(), []
        encoding = self.encoding
        if encoding == "fast":
            encode, warnings = fast_encode_config(encode, cameras)
            encoding = "fast" if not warnings else "reference"
        if encoding == "reference":
            warnings += check_encoder_limits(encode, cameras)
        self.folder.write_json(self.folder.config_path("encode"), encode)
        self.folder.write_json(self.folder.config_path("mux"), templates.mux())
        self.folder.write_json(self.folder.config_path("decode"), templates.decode())
        write_qp_file(self.folder.qp_path())
        return encoding, warnings

    def _write_camera(self, camera_id: str, near_m: float, progress) -> dict:
        entry = self.rig.entry(camera_id)
        settings = self.settings[camera_id]
        scale = self.scales[camera_id]
        width, height = scaled_size(entry.texture_resolution, scale)
        info = self.recording.manifest.cameras[camera_id]
        preparer = CameraImagePreparer(settings, load_static_mask(settings), load_lens_profile(settings))
        cancelled = lambda: self._cancelled
        warnings = []
        maps = preparer.undistortion_maps(*info.resolution)
        if entry.preparation.get("undistorted") and maps is None:
            warnings.append("calibrated undistorted but no lens profile now: texture NOT undistorted")
        texture = write_texture_video(self.recording.open_video(camera_id), self.timeline.frame_index[camera_id],
                                      self.folder.texture_path(camera_id, width, height),
                                      info.flip != settings.flip, maps, preparer.eye_rows(info.resolution[1]),
                                      (width, height), lambda pct, msg: progress(pct / 2, msg), cancelled, scale)
        record = self.depth.model_record(camera_id)
        wraps = entry.projection != "perspective" and record.crop_box[0] == 0 and record.crop_box[2] == record.source_size[0]
        upsampler = DepthUpsampler.build(record, (width, height), record.eye_rows[0] if record.eye_rows else 0, wraps,
                                         scale)
        depth, valid = self.depth.open_final(camera_id)
        geometry = write_depth_video(depth, valid, upsampler, near_m, self.folder.depth_path(camera_id, width, height),
                                     lambda pct, msg: progress(50 + pct / 2, msg), cancelled)
        del depth, valid
        if geometry["closer_than_near"] > 0.01:
            warnings.append(f"{100 * geometry['closer_than_near']:.1f} % of the depth is closer than near (clipped)")
        return {"texture": texture, "depth": geometry, "warnings": warnings}
