"""Run long sequences as overlapping windows and merge them into one consistent reconstruction.

Why this works: every frame carries its *own* radial depth map and a camera-to-world pose.
If a frame ``i`` appears in two windows A (already merged) and B, then B's frame-i data differs
from A's by one similarity transform ``X_A = s * R * X_B + t`` where

* ``s``  = median over pixels of ``depth_A[i] / depth_B[i]``  (depth lives in window-local units),
* ``R``  = ``R_A[i] @ R_B[i]^T``,
* ``t``  = ``c_A[i] - s * R @ c_B[i]``                        (c = camera centre).

With several shared frames the estimates are averaged (median scale, chordal-mean rotation).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .geometry import project_to_so3


class StitchError(RuntimeError):
    pass


def plan_windows(n: int, size: Optional[int], overlap: int) -> List[Tuple[int, int]]:
    """Half-open index windows ``[(s0, e0), ...]`` covering ``range(n)`` with ``overlap`` shared frames."""
    if size is None or size >= n:
        return [(0, n)]
    if size < 2:
        raise ValueError("window_size must be >= 2")
    if not 1 <= overlap < size:
        raise ValueError(f"window_overlap must satisfy 1 <= overlap < window_size ({size}); got {overlap}")
    step = size - overlap
    wins, s = [], 0
    while True:
        e = min(s + size, n)
        wins.append((s, e))
        if e >= n:
            return wins
        s += step


@dataclass
class Sim3:
    scale: float
    R: np.ndarray
    t: np.ndarray
    n_shared: int
    scale_spread: float      # std of log(scale) across shared frames (0 = perfectly consistent)
    rot_spread_deg: float    # max angle between per-frame rotation estimates and the mean
    trans_spread: float      # max distance between per-frame translation estimates (merged units)

    def to_dict(self) -> dict:
        return dict(scale=float(self.scale), n_shared=int(self.n_shared),
                    scale_spread=float(self.scale_spread), rot_spread_deg=float(self.rot_spread_deg),
                    trans_spread=float(self.trans_spread))


def estimate_sim3(
    ref_depth: Sequence[np.ndarray], ref_pose: np.ndarray,
    src_depth: Sequence[np.ndarray], src_pose: np.ndarray,
    min_pixels: int = 64,
) -> Sim3:
    """Similarity mapping *src* window coordinates onto *ref* coordinates from shared frames."""
    scales, Rs, cs_ref, cs_src = [], [], [], []
    for dr, ds, Pr, Ps in zip(ref_depth, src_depth, ref_pose, src_pose):
        ok = np.isfinite(dr) & np.isfinite(ds) & (dr > 0) & (ds > 0)
        if ok.sum() < min_pixels:
            continue
        scales.append(float(np.median(dr[ok] / ds[ok])))
        Rs.append(Pr[:3, :3].astype(np.float64) @ Ps[:3, :3].astype(np.float64).T)
        cs_ref.append(Pr[:3, 3].astype(np.float64))
        cs_src.append(Ps[:3, 3].astype(np.float64))
    if not scales:
        raise StitchError("No usable shared frames (valid depth) between consecutive windows.")
    s = float(np.median(scales))
    R = project_to_so3(np.sum(Rs, axis=0))
    ts = [cr - s * R @ cs for cr, cs in zip(cs_ref, cs_src)]
    t = np.mean(ts, axis=0)
    rot_dev = [np.degrees(np.arccos(np.clip((np.trace(R.T @ Ri) - 1) / 2, -1, 1))) for Ri in Rs]
    return Sim3(
        scale=s, R=R, t=t, n_shared=len(scales),
        scale_spread=float(np.std(np.log(scales))) if len(scales) > 1 else 0.0,
        rot_spread_deg=float(max(rot_dev)),
        trans_spread=float(max(np.linalg.norm(x - t) for x in ts)),
    )


def stitch_windows(
    windows: List[Tuple[int, int]],
    depths: List[np.ndarray],
    poses: List[np.ndarray],
    global_points: Optional[List[Optional[np.ndarray]]] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], List[dict]]:
    """Merge per-window predictions into the frame/scale of window 0.

    Args:
        windows: ``[(start, end), ...]`` (half-open, global frame indices).
        depths:  per-window ``(w, H, W)`` radial depth.
        poses:   per-window ``(w, 4, 4)`` camera-to-world poses in that window's own frame.
        global_points: optional per-window ``(w, H, W, 3)`` points in that window's frame.

    Returns: ``(depth (S,H,W), poses (S,4,4), global_points | None, diagnostics)``
    """
    n = max(e for _, e in windows)
    H, W = depths[0].shape[-2:]
    out_depth = np.full((n, H, W), np.nan, np.float32)
    out_pose = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
    have_gp = global_points is not None and all(g is not None for g in global_points)
    out_gp = np.full((n, H, W, 3), np.nan, np.float32) if have_gp else None
    placed = np.zeros(n, dtype=bool)
    diag: List[dict] = []

    for k, ((s0, e0), d, P) in enumerate(zip(windows, depths, poses)):
        if k == 0:
            tf = None
        else:
            shared = [i for i in range(s0, e0) if placed[i]]
            if not shared:
                raise StitchError(f"Window {k} shares no frame with the merged result; increase window_overlap.")
            tf = estimate_sim3(
                [out_depth[i] for i in shared], out_pose[shared],
                [d[i - s0] for i in shared], P[[i - s0 for i in shared]],
            )
            diag.append(tf.to_dict())
        for j, i in enumerate(range(s0, e0)):
            if placed[i]:
                continue                       # keep the earlier window's (already merged) estimate
            if tf is None:
                out_depth[i], out_pose[i] = d[j], P[j]
                if have_gp:
                    out_gp[i] = global_points[k][j]
            else:
                out_depth[i] = d[j] * tf.scale
                Pn = np.eye(4)
                Pn[:3, :3] = tf.R @ P[j][:3, :3]
                Pn[:3, 3] = tf.scale * (tf.R @ P[j][:3, 3]) + tf.t
                out_pose[i] = Pn
                if have_gp:
                    out_gp[i] = tf.scale * (global_points[k][j] @ tf.R.T) + tf.t
            placed[i] = True
    return out_depth, out_pose, out_gp, diag
