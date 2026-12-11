"""recording_timeline.py – 4.2: which recorded frame each camera contributes at each clip tick.

The recorder writes one row per snapshot, and row k is frame k in every camera's .yuv. Snapshots
run at about the time-reference camera's rate, so a slower camera repeats frames. The clip fps
is the lowest common rate: floor(the slowest camera's real rate), and the ticks sit on a regular
grid at that fps, each taking the nearest snapshot row.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CameraId = str
RATE_TOLERANCE = 0.03


def _rate_from_changes(times: np.ndarray, content_ids: np.ndarray) -> float:
    """Different frames per second: (changes − 1) / (last change − first change). With fewer than
    2 changes in the clip: the number of different images over the clip length."""
    changes = np.flatnonzero(np.diff(content_ids)) + 1
    if len(changes) >= 2 and times[changes[-1]] > times[changes[0]]:
        return float((len(changes) - 1) / (times[changes[-1]] - times[changes[0]]))
    span = float(times[-1] - times[0])
    return float(len(np.unique(content_ids)) / span) if span > 0 else 1.0


@dataclass
class DepthJobSettings:
    clip_start_s: float                   # from the first snapshot
    clip_end_s: float
    camera_ids: list[CameraId]


@dataclass
class RecordingTimeline:
    fps: int
    tick_times: np.ndarray                          # (T,) reference_ntp of the row each tick took
    rows: np.ndarray                                # (T,) snapshot row each tick took
    frame_index: dict[CameraId, np.ndarray]         # (T,) frame index into the camera's .yuv
    is_repeat: dict[CameraId, np.ndarray]           # (T,) bool: same image as the previous tick (not inferred)
    camera_rates: dict[CameraId, float]             # different frames per second in the clip
    sync_quality_ms: np.ndarray                     # (T,) max |residual| over the cameras at that row
    report: dict = field(default_factory=dict)      # drops, aligner off, repeats by reason, sync flags
    warnings: list[str] = field(default_factory=list)

    @property
    def tick_count(self) -> int:
        return len(self.rows)

    @classmethod
    def build_from(cls, rows: list, job: DepthJobSettings) -> "RecordingTimeline":
        """`rows`: RecordingFolder.read_snapshot_log()."""
        if not rows:
            raise ValueError("the recording has no snapshot")
        start = rows[0].reference_ntp
        clip = [r for r in rows if job.clip_start_s - 1e-6 <= r.reference_ntp - start <= job.clip_end_s + 1e-6]
        if not clip:
            raise ValueError(f"no snapshot between {job.clip_start_s} s and {job.clip_end_s} s")
        times = np.array([r.reference_ntp for r in clip])
        duration = float(times[-1] - times[0])
        cameras = list(job.camera_ids)

        # content id per row: a new image unless the row repeats the previous one (or the file stopped)
        content, first_row_of = {}, {}
        for camera_id in cameras:
            ids, last, first = [], -1, {}
            for r in rows:
                repeated = (camera_id not in r.camera_ntp or r.repeated_missing.get(camera_id)
                            or r.repeated_same_frame.get(camera_id))
                if not repeated or last < 0:
                    last += 1
                    first[last] = r.row
                ids.append(last)
            content[camera_id], first_row_of[camera_id] = np.array(ids), first
        clip_rows = np.array([r.row for r in clip])
        # Real rate = from the times the camera's image CHANGES (counting frames in a window
        # over-counts a slow camera by up to one frame at the window edges)
        rates = {c: _rate_from_changes(times, content[c][clip_rows]) for c in cameras}
        slowest = min(rates.values()) if rates else 1.0
        # change times sit on the snapshot grid, so a rate is off by up to ~1 row per clip: 3 % slack,
        # or a 24 fps camera measured 23.8 would give a 23 fps clip
        fps = max(1, int(np.floor(slowest * (1 + RATE_TOLERANCE))))
        warnings = []
        if slowest < 1:
            warnings.append(f"the slowest camera gives only {slowest:.2f} different frames/s: clip fps set to 1")

        # regular ticks, each takes the nearest row
        tick_count = int(np.floor(duration * fps + 1e-9)) + 1
        targets = times[0] + np.arange(tick_count) / fps
        if len(times) == 1:
            nearest = np.zeros(tick_count, int)
        else:
            nearest = np.clip(np.searchsorted(times, targets), 1, len(times) - 1)
            nearest -= ((targets - times[nearest - 1]) < (times[nearest] - targets)).astype(int)
        tick_rows = clip_rows[nearest]
        frame_index, is_repeat = {}, {}
        for c in cameras:
            ids = content[c][tick_rows]
            frame_index[c] = np.array([first_row_of[c][i] for i in ids])
            is_repeat[c] = np.concatenate([[False], ids[1:] == ids[:-1]])
        by_row = {r.row: r for r in clip}
        sync = np.array([max([abs(by_row[row].residual_ms.get(c, 0.0)) for c in cameras] or [0.0]) for row in tick_rows])

        limit_ms = 1000.0 / (2 * fps)
        flagged = int(np.sum(sync > limit_ms))
        report = {
            "clip_s": [job.clip_start_s, job.clip_end_s], "duration_s": duration, "snapshots": len(clip),
            "fps": fps, "ticks": tick_count, "camera_rates": rates,
            "frames_to_infer": {c: int(np.sum(~is_repeat[c])) for c in cameras},
            "dropped_snapshots": int(sum(r.dropped_before for r in clip[1:])),
            "aligner_off_rows": int(sum(not r.aligner_enabled for r in clip)),
            "repeated_rows": {c: {"missing": int(sum(bool(r.repeated_missing.get(c)) for r in clip)),
                                  "same_frame": int(sum(bool(r.repeated_same_frame.get(c)) for r in clip))}
                              for c in cameras},
            "sync_max_ms": float(sync.max()), "sync_limit_ms": limit_ms, "sync_flagged_ticks": flagged,
        }
        if flagged:
            warnings.append(f"{flagged} of {tick_count} ticks have cameras more than {limit_ms:.0f} ms apart "
                            f"(half a tick at {fps} fps)")
        if report["aligner_off_rows"]:
            warnings.append(f"{report['aligner_off_rows']} snapshots in the clip were recorded with alignment OFF")
        return cls(fps, times[nearest], tick_rows, frame_index, is_repeat, rates, sync, report, warnings)

    def save(self, path: Path) -> None:
        data = {"fps": self.fps, "tick_times": self.tick_times.tolist(), "rows": self.rows.tolist(),
                "frame_index": {c: v.tolist() for c, v in self.frame_index.items()},
                "is_repeat": {c: v.tolist() for c, v in self.is_repeat.items()},
                "camera_rates": self.camera_rates, "sync_quality_ms": self.sync_quality_ms.tolist(),
                "report": self.report, "warnings": self.warnings}
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RecordingTimeline":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(int(d["fps"]), np.array(d["tick_times"]), np.array(d["rows"], int),
                   {c: np.array(v, int) for c, v in d["frame_index"].items()},
                   {c: np.array(v, bool) for c, v in d["is_repeat"].items()},
                   {c: float(v) for c, v in d["camera_rates"].items()}, np.array(d["sync_quality_ms"]),
                   d.get("report", {}), d.get("warnings", []))
