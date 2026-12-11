"""recording_depth_step.py – block 4 orchestrator: recording + rig → depth/.

Built so far: `validate` (4.1), `build_timeline` (4.2) — 3.1; `check_cameras_not_moved` (4.3),
`estimate_depth` (4.4–4.5: prepare, chunked inference, resume, cancel) — 3.2;
`reference_depth` (4.6), `fit_scale` (4.7) — 3.3; `stabilise_depth` (4.8) — 3.4; `report`, `run_all` (4.9) — 3.5.
"""
from __future__ import annotations

import hashlib
import time
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from depth.camera_movement import CameraMovement, measure_camera_movement
from depth.depth_fit import DepthScaleFit, build_reference_depth, fit_depth_scale, static_pixels, tile_index
from depth.depth_folder import DepthFolder
from depth.depth_report import cross_reproject, depth_precision_table, depth_preview, report_near
from depth.depth_stabilisation import stabilise
from depth.depth_inference import (IMAGE_MODEL_CHUNK, OVERLAP_RATIO_WARNING, VIDEO_MODEL_CHUNK, VIDEO_MODEL_OVERLAP,
                                   overlap_ratio, plan_chunks)
from depth.depth_job import check_recording_against_rig, check_settings_against_rig
from depth.recording_timeline import DepthJobSettings, RecordingTimeline
from intrinsics.intrinsics_profile import load_lens_profile
from pose_calibration.estimation_step import GroupEstimation
from models.model_adapters import ModelRunCancelled, run_model_on_folder
from recording_files.recording_folder import RecordingFolder, RecordingIssue
from shared.camera_rig import CameraRig
from shared.camera_settings import CameraSettings
from shared.image_preparation import FULL_RESOLUTION, CameraImagePreparer, load_static_mask, read_colour_image

CameraId = str


class RecordingDepthStep:
    def __init__(self, recording: RecordingFolder, rig: CameraRig, rig_path: Path, depth_folder: DepthFolder,
                 settings: dict[CameraId, CameraSettings], adapters: dict | None, runner, job: DepthJobSettings):
        self.recording, self.rig, self.rig_path = recording, rig, Path(rig_path)
        self.depth_folder, self.settings = depth_folder, settings
        self.adapters, self.runner, self.job = adapters or {}, runner, job
        self.chunk_sizes = {"image": IMAGE_MODEL_CHUNK, "video": VIDEO_MODEL_CHUNK, "overlap": VIDEO_MODEL_OVERLAP}
        self._timeline: RecordingTimeline | None = None
        self._preparers: dict[CameraId, CameraImagePreparer] = {}
        self._cancelled = False

    # ── 4.1 / 4.2 ──
    def validate(self) -> list[RecordingIssue]:
        """Every 4.1 warning: the recording itself, recording ↔ rig, current settings ↔ rig, and the
        job's cameras. Nothing blocks."""
        issues = self.recording.find_issues(self.settings)
        issues += check_recording_against_rig(self.recording, self.rig)
        issues += check_settings_against_rig(self.settings, self.rig)
        rig_ids = {c.camera_id for c in self.rig.cameras}
        for camera_id in self.job.camera_ids:
            if camera_id not in rig_ids or camera_id not in self.recording.manifest.cameras:
                issues.append(RecordingIssue(camera_id, "chosen for depth but not both calibrated and recorded", True))
        return issues

    def build_timeline(self) -> RecordingTimeline:
        """4.1.7 rig copy, then the timeline → depth/timeline.json."""
        self.depth_folder.save_rig_copy(self.rig_path)
        self._timeline = RecordingTimeline.build_from(self.recording.read_snapshot_log(), self.job)
        self.depth_folder.save_timeline(self._timeline)
        return self._timeline

    @property
    def timeline(self) -> RecordingTimeline:
        if self._timeline is None:
            self._timeline = self.depth_folder.load_timeline()
        return self._timeline

    # ── shared ──
    def preparer(self, camera_id: CameraId) -> CameraImagePreparer:
        if camera_id not in self._preparers:
            settings = self.settings[camera_id]
            self._preparers[camera_id] = CameraImagePreparer(settings, load_static_mask(settings),
                                                             load_lens_profile(settings))
        return self._preparers[camera_id]

    def _target(self, camera_id: CameraId):
        adapter = self.adapters.get(camera_id)
        return adapter.preparation_target() if adapter is not None else FULL_RESOLUTION

    def read_prepared(self, camera_id: CameraId, frame_index: int, target=None):
        """Recorded frame → turned as configured → prepared like the calibration stills."""
        frame = self.recording.read_bgr_as_configured(camera_id, int(frame_index), self.settings[camera_id])
        return self.preparer(camera_id).prepare(frame, target or self._target(camera_id))

    def cancel(self) -> None:
        self._cancelled = True
        if self.runner is not None:
            self.runner.cancel()

    # ── 4.3 ──
    def check_cameras_not_moved(self) -> dict[CameraId, CameraMovement]:
        """Tick-0 frame vs the calibration still, both prepared for the camera's depth model."""
        results = {}
        for camera_id in self.job.camera_ids:
            entry = self.rig.entry(camera_id)
            target = self._target(camera_id)
            try:
                still = self.preparer(camera_id).prepare(read_colour_image(entry.calibration_still_path), target)
                frame = self.read_prepared(camera_id, self.timeline.frame_index[camera_id][0], target)
            except Exception as error:                     # a warning, never a stop
                results[camera_id] = CameraMovement(camera_id, entry.projection, None, None, 0, False,
                                                    f"can't tell: {type(error).__name__}: {error}")
                continue
            results[camera_id] = measure_camera_movement(camera_id, still, frame, entry.projection, entry.lat_range_deg)
        return results

    # ── 4.4 / 4.5 ──
    def frames_to_infer(self, camera_id: CameraId) -> np.ndarray:
        """Recorded frame indices of the clip's new images, in time order (repeats are not inferred)."""
        return self.timeline.frame_index[camera_id][~self.timeline.is_repeat[camera_id]]

    def input_hash(self, camera_id: CameraId) -> str:
        """Everything that changes the raw depth: same hash → the saved raw depth is reused."""
        adapter = self.adapters[camera_id]
        info = self.recording.manifest.cameras[camera_id]
        environment = adapter.environment
        key = {
            "camera": camera_id, "model": type(adapter).__name__, "checkpoint": str(environment.checkpoint_path),
            "target": repr(adapter.preparation_target()), "settings": self.settings[camera_id].preparation_fingerprint(),
            "recording": str(self.recording.path.resolve()), "start": self.recording.manifest.start_time,
            "file_size": (self.recording.path / info.video_file).stat().st_size, "recorded_flip": info.flip,
            "frames": self.frames_to_infer(camera_id).tolist(), "chunks": self.chunk_sizes,
        }
        return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]

    def estimate_depth(self, camera_id: CameraId, progress) -> dict:
        """Raw model depth of every new frame → depth/raw/. Skipped when the inputs are unchanged.
        Raises ModelRunCancelled / ModelRunError (the caller turns a failure into a warning)."""
        input_hash = self.input_hash(camera_id)
        if self.depth_folder.raw_input_hash(camera_id) == input_hash:
            progress.log(f"{camera_id}: raw depth already computed for these frames: reused")
            return self.depth_folder.raw_info(camera_id)
        adapter = self.adapters[camera_id]
        frames = self.frames_to_infer(camera_id)
        if adapter.is_video_model:
            chunks = plan_chunks(len(frames), self.chunk_sizes["video"], self.chunk_sizes["overlap"])
        else:
            chunks = plan_chunks(len(frames), self.chunk_sizes["image"])
        work = self.depth_folder.work_folder(camera_id)
        depth_out = valid_out = record = None
        ratios, warnings, written = [], [], 0
        for number, (start, end) in enumerate(chunks):
            shutil.rmtree(work, ignore_errors=True)
            input_folder, output_folder = work / "in", work / "out"
            input_folder.mkdir(parents=True)
            names = [f"{i:06d}" for i in range(start, end)]          # zero-padded: name order = time order
            masks = []
            for i, name in zip(range(start, end), names):
                if self._cancelled:
                    raise ModelRunCancelled(f"{camera_id}: cancelled")
                prepared = self.read_prepared(camera_id, frames[i], adapter.preparation_target())
                adapter.write_input(prepared, name, input_folder)
                masks.append(prepared.valid_mask)
                record = record or prepared.record
                progress(int(100 * (written + i - start + 1) / max(1, len(frames))),
                         f"{camera_id}: preparing frame {i + 1}/{len(frames)} (chunk {number + 1}/{len(chunks)})")
            progress(int(100 * written / max(1, len(frames))), f"{camera_id}: {type(adapter).__name__} on "
                     f"{end - start} frames (chunk {number + 1}/{len(chunks)})")
            result = run_model_on_folder(adapter, self.runner, names, input_folder, output_folder, progress.log)
            depth = result.depth_metres
            valid = np.stack([m if m.shape == depth.shape[1:] else
                              cv2.resize(m.astype(np.uint8), depth.shape[:0:-1], interpolation=cv2.INTER_NEAREST) > 0
                              for m in masks]) & np.isfinite(depth) & (depth > 0)
            warnings += result.warnings
            if depth_out is None:
                depth_out, valid_out = self.depth_folder.raw_depth_writer(camera_id, (len(frames), *depth.shape[1:]))
            keep_from = written - start                    # frames of this chunk already written (the overlap)
            if keep_from > 0:
                ratio = overlap_ratio(depth_out[start:written], depth[:keep_from], valid_out[start:written] & valid[:keep_from])
                if ratio is None:
                    warnings.append(f"chunk {number + 1}: overlap with the previous chunk not comparable: kept as is")
                else:
                    depth *= ratio
                    ratios.append(ratio)
                    if abs(ratio - 1) > OVERLAP_RATIO_WARNING:
                        warnings.append(f"chunk {number + 1}: depth scale jumped by {100 * (ratio - 1):+.0f} % at "
                                        "the chunk join (rescaled to match)")
            depth_out[written:end] = depth[keep_from:]
            valid_out[written:end] = valid[keep_from:]
            written = end
        shutil.rmtree(work, ignore_errors=True)
        depth_out.flush()
        valid_out.flush()
        info = {"camera_id": camera_id, "model": type(adapter).__name__, "depth_kind": adapter.depth_kind,
                "output_type": adapter.output_type, "record": record.to_dict(), "frames": frames.tolist(),
                "chunks": chunks, "overlap_ratios": ratios, "warnings": warnings, "input_hash": input_hash}
        self.depth_folder.save_raw_info(camera_id, info)                # last: the camera is done
        progress(100, f"{camera_id}: raw depth done ({len(frames)} frames)")
        return info

    # ── 4.6 / 4.7 ──
    def reference_depth(self, camera_id: CameraId):
        """Calibration depth × to_metres on the depth model's grid (see depth_fit.build_reference_depth)."""
        entry = self.rig.entry(camera_id)
        source = entry.depth_reference
        group = GroupEstimation.load(source.estimation_folder, source.group_name)
        info = self.depth_folder.raw_info(camera_id)
        return build_reference_depth(group.depth[source.index_in_group], group.valid[source.index_in_group],
                                     source.model_record, source.to_metres, source.depth_kind,
                                     self.depth_folder.model_record(camera_id), info["depth_kind"],
                                     entry.lat_range_deg if not entry.projection == "perspective" else None)

    def fit_scale(self, camera_id: CameraId, max_frames: int = 50, stride: int = 2) -> DepthScaleFit:
        """One k per camera on static, stable pixels of up to `max_frames` frames spread over the clip
        → depth_fit.json. Raises ValueError when the depth kinds differ."""
        reference = self.reference_depth(camera_id)
        depth, valid = self.depth_folder.open_raw(camera_id)
        frames = self.frames_to_infer(camera_id)
        target = self._target(camera_id)
        entry = self.rig.entry(camera_id)
        still = self.preparer(camera_id).prepare(read_colour_image(entry.calibration_still_path), target)
        still_gray = cv2.cvtColor(still.image_bgr, cv2.COLOR_BGR2GRAY)
        height, width = depth.shape[1:]
        tiles = tile_index(height, width)[::stride, ::stride]
        usable_reference = reference.weight > 0
        picked = np.unique(np.linspace(0, len(frames) - 1, min(len(frames), max_frames)).round().astype(int))
        samples, static_shares = [], []
        for j in picked:
            frame = self.read_prepared(camera_id, frames[j], target)
            gray = cv2.cvtColor(frame.image_bgr, cv2.COLOR_BGR2GRAY)
            static = static_pixels(gray, still_gray, frame.valid_mask & still.valid_mask)
            if static.shape != (height, width):
                static = cv2.resize(static.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
            prediction = np.asarray(depth[j], np.float32)
            stable = np.ones_like(static)
            for n in (j - 2, j + 2):
                if 0 <= n < len(frames):
                    with np.errstate(divide="ignore", invalid="ignore"):
                        stable &= np.abs(np.asarray(depth[n], np.float32) / prediction - 1) < 0.03
            base = valid[j] & usable_reference
            use = (base & static & stable)
            static_shares.append(use.sum() / max(1, base.sum()))
            use = use[::stride, ::stride]
            samples.append((reference.depth[::stride, ::stride][use], prediction[::stride, ::stride][use],
                            reference.weight[::stride, ::stride][use], tiles[use]))
        joined = [np.concatenate(parts) for parts in zip(*samples)]
        fit = fit_depth_scale(camera_id, *joined, float(np.mean(static_shares)), len(picked),
                              perspective=entry.projection == "perspective")
        fit.warnings = reference.notes + fit.warnings
        record = fit.to_dict()
        record.update(model=self.depth_folder.raw_info(camera_id)["model"], depth_kind=reference.depth_kind)
        self.depth_folder.save_fit(camera_id, record)
        return fit

    # ── 4.8 ──
    def frame_of_tick(self, camera_id: CameraId) -> np.ndarray:
        """For each tick, its row in the raw depth (a repeated tick shows the previous new frame)."""
        return np.maximum(np.cumsum(~self.timeline.is_repeat[camera_id]) - 1, 0)

    def stabilise_depth(self, camera_id: CameraId, progress) -> dict:
        """Raw depth × k → steady depth per tick → depth/<camera>.npy (S, h, w) float16 metres + _valid.npy.
        Needs fit_scale first. Raises ModelRunCancelled when cancelled."""
        k = self.depth_folder.load_fits()[camera_id]["k"]
        depth, valid = self.depth_folder.open_raw(camera_id)
        frames = self.frames_to_infer(camera_id)
        target = self._target(camera_id)
        height, width = depth.shape[1:]

        def read_gray(i):
            gray = cv2.cvtColor(self.read_prepared(camera_id, frames[i], target).image_bgr, cv2.COLOR_BGR2GRAY)
            return gray if gray.shape == (height, width) else cv2.resize(gray, (width, height),
                                                                         interpolation=cv2.INTER_AREA)

        rows = self.frame_of_tick(camera_id)
        out_depth, out_valid = self.depth_folder.final_depth_writer(camera_id, (len(rows), height, width))
        work = self.depth_folder.work_folder(camera_id)
        work.mkdir(parents=True, exist_ok=True)
        moving_store = np.lib.format.open_memmap(work / "moving.npy", mode="w+", dtype=np.uint8,
                                                 shape=(len(frames), height, (width + 7) // 8))
        reference = self.reference_depth(camera_id).depth
        try:
            stats = stabilise(read_gray, depth, valid, k, reference, not self.adapters[camera_id].is_video_model,
                              out_depth, out_valid, rows, moving_store,
                              progress=lambda pct, msg: progress(pct, f"{camera_id}: {msg}"),
                              cancelled=lambda: self._cancelled)
        except InterruptedError as error:
            raise ModelRunCancelled(f"{camera_id}: cancelled") from error
        finally:
            del moving_store
            shutil.rmtree(work, ignore_errors=True)
        out_depth.flush()
        out_valid.flush()
        fit = self.depth_folder.load_fits()[camera_id]
        fit["stabilisation"] = stats
        self.depth_folder.save_fit(camera_id, fit)
        return stats

    # ── 4.9 ──
    REPORT_TICKS = 10

    def report(self, progress) -> dict:
        """Cross-camera agreement on 10 ticks, precision tables, previews → depth_fit.json."""
        cameras = [c for c in self.job.camera_ids if self.depth_folder.has_final(c)]
        fits = self.depth_folder.load_fits()
        finals = {c: self.depth_folder.open_final(c) for c in cameras}
        records = {c: self.depth_folder.model_record(c) for c in cameras}
        ticks = np.unique(np.linspace(0, self.timeline.tick_count - 1,
                                      min(self.timeline.tick_count, self.REPORT_TICKS)).round().astype(int))
        pairs = {}
        for a in cameras:
            for b in cameras:
                if a == b:
                    continue
                found = [cross_reproject(self.rig.entry(a), records[a], finals[a][0][t], finals[a][1][t],
                                         self.rig.entry(b), records[b], finals[b][0][t], finals[b][1][t])
                         for t in ticks]
                found = [f for f in found if f]
                if found:
                    pairs[f"{a}>{b}"] = {"ratio": float(np.median([f["ratio"] for f in found])),
                                         "median_error": float(np.median([f["median_error"] for f in found])),
                                         "within_5_pct": float(np.mean([f["within_5_pct"] for f in found])),
                                         "points": int(sum(f["points"] for f in found)), "ticks": len(found)}
            progress(int(60 * (cameras.index(a) + 1) / len(cameras)), f"cross-camera check: {a}")
        self.depth_folder.previews_folder().mkdir(parents=True, exist_ok=True)
        for camera_id in cameras:
            depth, valid = finals[camera_id]
            sample = np.asarray(depth[ticks], np.float32)
            sample_valid = np.asarray(valid[ticks])
            near = report_near(sample, sample_valid)
            far = float(np.percentile(sample[sample_valid], 99.5)) if sample_valid.any() else near * 10
            # other cameras' view of this one: >1 = this camera reads long compared with the others
            seen = [v["ratio"] for k, v in pairs.items() if k.endswith(f">{camera_id}")]
            seen += [1 / v["ratio"] for k, v in pairs.items() if k.startswith(f"{camera_id}>")]
            fit = fits[camera_id]
            fit.update(record=records[camera_id].to_dict(), ticks=int(depth.shape[0]),
                       grid=[int(depth.shape[2]), int(depth.shape[1])],
                       scale_vs_other_cameras=float(np.median(seen)) if seen else None,
                       report_near_m=near, precision_10bit_mm=depth_precision_table(near))
            if seen and abs(fit["scale_vs_other_cameras"] - 1) > 0.05:
                fit.setdefault("warnings", []).append(
                    f"reads {100 * (fit['scale_vs_other_cameras'] - 1):+.0f} % compared with the other cameras")
            self.depth_folder.save_fit(camera_id, fit)
            for t in (ticks[0], ticks[len(ticks) // 2], ticks[-1]):
                image = depth_preview(np.asarray(depth[t], np.float32), np.asarray(valid[t]), near, far)
                cv2.imencode(".png", image)[1].tofile(str(self.depth_folder.previews_folder() / f"{camera_id}_tick{t:05d}.png"))
        del finals
        self.depth_folder.save_fit("_cross_camera", pairs)
        progress(100, "report written")
        return pairs

    def run_all(self, progress, delete_raw: bool = True) -> dict:
        """The whole block: validate, timeline, camera-moved check, then per camera inference → fit →
        stabilisation (a failing camera becomes a warning), report, raw arrays deleted. Cancel raises."""
        started = time.time()
        summary = {"issues": [i.message if not i.camera_id else f"{i.camera_id}: {i.message}" for i in self.validate()],
                   "warnings": [], "cameras_done": [], "cameras_failed": {}, "seconds": {}}
        self.build_timeline()
        summary["camera_moved"] = {c: m.message for c, m in self.check_cameras_not_moved().items()}
        summary["warnings"] += [f"{c}: {m}" for c, m in summary["camera_moved"].items() if m.startswith("MOVED")]
        for camera_id in self.job.camera_ids:
            camera_started = time.time()
            try:
                self.estimate_depth(camera_id, progress)
                fit = self.fit_scale(camera_id)
                summary["warnings"] += [f"{camera_id}: {w}" for w in fit.warnings]
                self.stabilise_depth(camera_id, progress)
                summary["cameras_done"].append(camera_id)
            except ModelRunCancelled:
                raise
            except Exception as error:                                # one camera failing doesn't stop the others
                summary["cameras_failed"][camera_id] = f"{type(error).__name__}: {error}"
                summary["warnings"].append(f"{camera_id}: no depth ({error})")
            summary["seconds"][camera_id] = round(time.time() - camera_started, 1)
        self.report(progress)
        summary["warnings"] += [f"{c}: {w}" for c in summary["cameras_done"]
                                for w in self.depth_folder.load_fits()[c].get("warnings", [])
                                if w.startswith("reads ")]
        if delete_raw:
            for camera_id in summary["cameras_done"]:
                self.depth_folder.delete_raw_arrays(camera_id)
        summary["seconds"]["total"] = round(time.time() - started, 1)
        self.depth_folder.save_fit("_summary", summary)
        return summary
