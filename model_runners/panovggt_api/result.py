"""Container for one reconstruction + exporters (numpy / OpenCV only)."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .frames import write_image_rgb
from .geometry import (
    depth_edge_mask,
    depth_to_local_points,
    mat_to_quat_xyzw,
    se3_inverse,
    transform_points,
)

_COLORMAPS = {
    "turbo": cv2.COLORMAP_TURBO, "viridis": cv2.COLORMAP_VIRIDIS, "plasma": cv2.COLORMAP_PLASMA,
    "magma": cv2.COLORMAP_MAGMA, "inferno": cv2.COLORMAP_INFERNO, "jet": cv2.COLORMAP_JET,
    "rainbow": cv2.COLORMAP_RAINBOW,
}


# --------------------------------------------------------------------------- #
#  free functions
# --------------------------------------------------------------------------- #
def depth_to_color(
    depth: np.ndarray, valid: Optional[np.ndarray] = None, colormap: str = "turbo",
    log_scale: bool = True, pmin: float = 2.0, pmax: float = 98.0,
) -> np.ndarray:
    """Radial depth ``(H, W)`` -> RGB uint8 visualisation (percentile-clipped, optional log scale)."""
    if colormap not in _COLORMAPS:
        raise ValueError(f"colormap must be one of {sorted(_COLORMAPS)}")
    d = np.asarray(depth, dtype=np.float32)
    ok = np.isfinite(d) & (d > 0)
    if valid is not None:
        ok &= valid
    out = np.zeros(d.shape + (3,), np.uint8)
    if not ok.any():
        return out
    lo, hi = np.percentile(d[ok], [pmin, pmax])
    dc = np.clip(d, lo, hi)
    if log_scale and lo > 0:
        a, b = np.log(lo + 1e-6), np.log(hi + 1e-6)
        norm = (np.log(dc + 1e-6) - a) / max(b - a, 1e-6)
    else:
        norm = (dc - lo) / max(hi - lo, 1e-6)
    u8 = (np.clip(np.nan_to_num(norm, nan=0.0, posinf=1.0, neginf=0.0), 0, 1) * 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, _COLORMAPS[colormap])
    out = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out[~ok] = 0
    return out


def voxel_downsample(xyz: np.ndarray, rgb: np.ndarray, voxel: float) -> Tuple[np.ndarray, np.ndarray]:
    """Average points/colours that fall in the same cubic voxel of edge ``voxel``."""
    if len(xyz) == 0 or voxel <= 0:
        return xyz, rgb
    q = np.floor(xyz / voxel).astype(np.int64)
    q -= q.min(axis=0)
    dims = q.max(axis=0) + 1
    if float(dims[0]) * float(dims[1]) * float(dims[2]) >= 2.0 ** 62:
        raise ValueError("voxel_size is too small for the extent of this point cloud")
    key = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
    _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    out_xyz = np.empty((len(counts), 3), np.float64)
    out_rgb = np.empty((len(counts), 3), np.float64)
    for c in range(3):
        out_xyz[:, c] = np.bincount(inv, weights=xyz[:, c], minlength=len(counts)) / counts
        out_rgb[:, c] = np.bincount(inv, weights=rgb[:, c].astype(np.float64), minlength=len(counts)) / counts
    return out_xyz.astype(np.float32), np.clip(out_rgb + 0.5, 0, 255).astype(np.uint8)


def write_ply(path: str, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Binary little-endian PLY with float xyz + uchar rgb."""
    assert len(xyz) == len(rgb), "xyz / rgb length mismatch"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                     ("r", "u1"), ("g", "u1"), ("b", "u1")])
    data["x"], data["y"], data["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    data["r"], data["g"], data["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(xyz)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())


def safe_filenames(names: Sequence[str]) -> List[str]:
    """File-system-safe, unique versions of frame names (Windows-forbidden characters replaced by '_')."""
    out, used = [], set()
    for n in names:
        b = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(n)).strip(" .") or "frame"
        c, k = b, 1
        while c.lower() in used:
            c, k = f"{b}_{k}", k + 1
        used.add(c.lower())
        out.append(c)
    return out


# --------------------------------------------------------------------------- #
#  result
# --------------------------------------------------------------------------- #
@dataclass
class ReconstructionResult:
    """Everything PanoVGGT predicted for one sequence.

    Units: the network is **not metric**.  ``depth`` and the translation part of
    ``camera_poses`` share one arbitrary scale (see :meth:`normalized`).
    """

    names: List[str]
    depth: np.ndarray                           # (S, H, W) float32, radial distance along each ray
    camera_poses: np.ndarray                    # (S, 4, 4) float32 camera-to-world
    images: Optional[np.ndarray] = None         # (S, H, W, 3) uint8 RGB at model resolution
    masks: Optional[np.ndarray] = None          # (S, H, W) bool, True = valid
    global_points: Optional[np.ndarray] = None  # (S, H, W, 3) float32, optional extra head
    meta: Dict = field(default_factory=dict)

    # ---- basic info ------------------------------------------------------ #
    def __len__(self) -> int:
        return len(self.names)

    @property
    def resolution(self) -> Tuple[int, int]:
        return tuple(self.depth.shape[-2:])

    def index_of(self, name: str) -> int:
        return self.names.index(name)

    @property
    def camera_centers(self) -> np.ndarray:
        return self.camera_poses[:, :3, 3]

    @property
    def world_to_camera(self) -> np.ndarray:
        return se3_inverse(self.camera_poses)

    def valid_depth(self) -> np.ndarray:
        ok = np.isfinite(self.depth) & (self.depth > 0)
        return ok if self.masks is None else ok & self.masks

    @property
    def mean_radial_depth(self) -> float:
        ok = self.valid_depth()
        return float(self.depth[ok].mean()) if ok.any() else float("nan")

    # ---- geometry -------------------------------------------------------- #
    def points_local(self, frames: Optional[Sequence[int]] = None) -> np.ndarray:
        """Camera-frame points ``(S', H, W, 3)`` (= unit ray x radial depth)."""
        d = self.depth if frames is None else self.depth[list(frames)]
        return depth_to_local_points(d)

    def points_world(self, frames: Optional[Sequence[int]] = None) -> np.ndarray:
        """World-frame points ``(S', H, W, 3)``, computed in float32 as pose @ local point."""
        idx = list(range(len(self))) if frames is None else list(frames)
        return transform_points(self.camera_poses[idx], self.points_local(idx))

    def point_mask(
        self, min_depth: Optional[float] = None, max_depth: Optional[float] = None,
        edge_rtol: Optional[float] = None, use_masks: bool = True,
    ) -> np.ndarray:
        """Boolean ``(S, H, W)`` mask of pixels worth exporting."""
        ok = np.isfinite(self.depth) & (self.depth > 0)
        if use_masks and self.masks is not None:
            ok &= self.masks
        if min_depth is not None:
            ok &= self.depth >= min_depth
        if max_depth is not None:
            ok &= self.depth <= max_depth
        if edge_rtol is not None:
            ok &= ~depth_edge_mask(self.depth, edge_rtol, valid=ok)
        return ok

    def point_cloud(
        self, frames: Optional[Sequence[int]] = None, space: str = "world",
        min_depth: Optional[float] = None, max_depth: Optional[float] = None,
        edge_rtol: Optional[float] = None, use_masks: bool = True,
        voxel_size: Optional[float] = None, max_points: Optional[int] = None, seed: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Merged coloured point cloud ``(xyz float32 (N,3), rgb uint8 (N,3))``.

        ``space``: ``"world"`` (pose @ local, default), ``"local"`` (camera frame), or
        ``"global"`` (the optional global-points head, needs ``PanoVGGT.load(global_points=True)``).
        ``edge_rtol`` (e.g. 0.05-0.1) drops "flying pixels" at depth discontinuities.
        """
        if space not in ("world", "local", "global"):
            raise ValueError("space must be 'world', 'local' or 'global'")
        if space == "global" and self.global_points is None:
            raise ValueError("This result has no global_points (load the model with global_points=True).")
        idx = list(range(len(self))) if frames is None else list(frames)
        keep = self.point_mask(min_depth, max_depth, edge_rtol, use_masks)
        xs, cs = [], []
        for i in idx:
            m = keep[i]
            if not m.any():
                continue
            if space == "world":
                pts = transform_points(self.camera_poses[i:i + 1], depth_to_local_points(self.depth[i:i + 1]))[0]
            elif space == "local":
                pts = depth_to_local_points(self.depth[i])
            else:
                pts = self.global_points[i]
            fin = m & np.isfinite(pts).all(axis=-1)
            xs.append(pts[fin])
            if self.images is not None:
                cs.append(self.images[i][fin])
            else:
                cs.append(np.full((int(fin.sum()), 3), 160, np.uint8))
        if not xs:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        xyz = np.concatenate(xs).astype(np.float32, copy=False)
        rgb = np.concatenate(cs)
        if voxel_size:
            xyz, rgb = voxel_downsample(xyz, rgb, voxel_size)
        if max_points and len(xyz) > max_points:
            sel = np.random.default_rng(seed).choice(len(xyz), max_points, replace=False)
            sel.sort()
            xyz, rgb = xyz[sel], rgb[sel]
        return xyz, rgb

    def depth_color(self, i: int, colormap: str = "turbo", log_scale: bool = True) -> np.ndarray:
        valid = None if self.masks is None else self.masks[i]
        return depth_to_color(self.depth[i], valid, colormap, log_scale)

    # ---- scale ----------------------------------------------------------- #
    def rescaled(self, factor: float) -> "ReconstructionResult":
        """Multiply every length (depth, camera translations, global points) by ``factor``."""
        poses = self.camera_poses.copy()
        poses[:, :3, 3] *= factor
        meta = dict(self.meta)
        meta["applied_scale"] = float(meta.get("applied_scale", 1.0)) * float(factor)
        return replace(
            self, depth=(self.depth * factor).astype(np.float32), camera_poses=poses,
            global_points=None if self.global_points is None else (self.global_points * factor).astype(np.float32),
            meta=meta,
        )

    def normalized(self) -> "ReconstructionResult":
        """Rescale so the mean radial depth is 1 (mirrors the normalisation used in training)."""
        m = self.mean_radial_depth
        if not np.isfinite(m) or m <= 0:
            raise ValueError("Cannot normalise: no valid depth")
        return self.rescaled(1.0 / m)

    # ---- export ---------------------------------------------------------- #
    def poses_as_dicts(self) -> List[dict]:
        quats = mat_to_quat_xyzw(self.camera_poses[:, :3, :3])
        ts = self.meta.get("timestamps")
        out = []
        for i, nm in enumerate(self.names):
            out.append({
                "name": nm,
                "timestamp": None if ts is None else ts[i],
                "camera_to_world": self.camera_poses[i].astype(float).tolist(),
                "position": self.camera_poses[i, :3, 3].astype(float).tolist(),
                "quaternion_xyzw": quats[i].tolist(),
            })
        return out

    def save_poses(self, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "poses.json"), "w") as f:
            json.dump({"convention": "camera_to_world, OpenCV axes (x right, y down, z forward); "
                                     "units are arbitrary (not metric)",
                       "frames": self.poses_as_dicts()}, f, indent=2)
        # TUM trajectory format: "t tx ty tz qx qy qz qw" (c2w) - readable by evo & friends
        ts = self.meta.get("timestamps") or list(range(len(self)))
        quats = mat_to_quat_xyzw(self.camera_poses[:, :3, :3])
        with open(os.path.join(out_dir, "trajectory_tum.txt"), "w") as f:
            for t, p, q in zip(ts, self.camera_centers, quats):
                f.write(f"{t:.6f} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}\n")

    def save_npz(self, path: str, include_images: bool = False) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        arrays = {"depth": self.depth, "camera_poses": self.camera_poses,
                  "names": np.array(self.names), "meta_json": np.array(json.dumps(self.meta, default=str))}
        if self.masks is not None:
            arrays["masks"] = self.masks
        if self.global_points is not None:
            arrays["global_points"] = self.global_points
        if include_images and self.images is not None:
            arrays["images"] = self.images
        np.savez_compressed(path, **arrays)

    @classmethod
    def load_npz(cls, path: str) -> "ReconstructionResult":
        z = np.load(path, allow_pickle=False)
        get = lambda k: z[k] if k in z.files else None  # noqa: E731
        return cls(names=[str(n) for n in z["names"]], depth=z["depth"], camera_poses=z["camera_poses"],
                   images=get("images"), masks=get("masks"), global_points=get("global_points"),
                   meta=json.loads(str(z["meta_json"])))

    def to_html(self, path: str, **kwargs) -> str:
        """Write an interactive, self-contained HTML viewer (cameras, trajectory, point cloud, parameters).

        kwargs: ``max_points`` (250k), ``edge_rtol`` (0.08), ``title``.  See :mod:`panovggt_api.viz`.
        """
        from .viz import export_html

        return export_html(self, path, **kwargs)

    def save(
        self, out_dir: str, *, npz: bool = True, poses: bool = True, depth_vis: bool = True,
        ply: bool = True, per_frame_ply: bool = False, include_images_in_npz: bool = False,
        colormap: str = "turbo", html: bool = False, **cloud_kwargs,
    ) -> Dict[str, str]:
        """Write results under ``out_dir`` and return ``{what: path}``.

        ``cloud_kwargs`` go to :meth:`point_cloud` (``voxel_size``, ``max_points``, ``edge_rtol``,
        ``max_depth`` ...).  Layout::

            result.npz  poses.json  trajectory_tum.txt  depth_vis/<name>.png
            pointcloud.ply  [pointcloud_global.ply]  [per_frame/<name>.ply]
        """
        cloud_kwargs.pop("space", None)
        cloud_kwargs.pop("frames", None)
        os.makedirs(out_dir, exist_ok=True)
        written: Dict[str, str] = {}
        if npz:
            p = os.path.join(out_dir, "result.npz")
            self.save_npz(p, include_images=include_images_in_npz)
            written["npz"] = p
        if poses:
            self.save_poses(out_dir)
            written["poses"] = os.path.join(out_dir, "poses.json")
            written["trajectory_tum"] = os.path.join(out_dir, "trajectory_tum.txt")
        if depth_vis:
            d = os.path.join(out_dir, "depth_vis")
            os.makedirs(d, exist_ok=True)
            for i, nm in enumerate(safe_filenames(self.names)):
                write_image_rgb(os.path.join(d, f"{nm}.png"), self.depth_color(i, colormap))
            written["depth_vis"] = d
        if ply:
            xyz, rgb = self.point_cloud(**cloud_kwargs)
            p = os.path.join(out_dir, "pointcloud.ply")
            write_ply(p, xyz, rgb)
            written["pointcloud"] = p
            if self.global_points is not None:
                xyz, rgb = self.point_cloud(space="global", **cloud_kwargs)
                p = os.path.join(out_dir, "pointcloud_global.ply")
                write_ply(p, xyz, rgb)
                written["pointcloud_global"] = p
        if per_frame_ply:
            d = os.path.join(out_dir, "per_frame")
            for i, nm in enumerate(safe_filenames(self.names)):
                xyz, rgb = self.point_cloud(frames=[i], space="local", **cloud_kwargs)
                write_ply(os.path.join(d, f"{nm}.ply"), xyz, rgb)
            written["per_frame"] = d
        if html:
            from .viz import export_html

            p = os.path.join(out_dir, "viewer.html")
            export_html(self, p, title=os.path.basename(os.path.normpath(out_dir)),
                        edge_rtol=cloud_kwargs.get("edge_rtol", 0.08))
            written["viewer"] = p
        return written
