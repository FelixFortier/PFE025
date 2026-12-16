"""Numpy-only geometry helpers (this module never imports torch).

Conventions (identical to ``PanoVGGTModel``):

* Camera frame: OpenCV style, x right, y down, z forward.
* Equirectangular pixel ``(row v, col u)`` -> longitude ``phi = ((u+0.5)/W - 0.5) * 2pi``,
  latitude ``theta = -((v+0.5)/H - 0.5) * pi``.  The image centre looks along +z, the top
  row looks along -y (up), the right side looks along +x.
* ``camera_poses`` are camera-to-world (c2w) 4x4 matrices.
* ``depth`` is *radial* (Euclidean distance along the ray), not z-depth.
"""
from __future__ import annotations

import functools
from typing import Optional, Tuple

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
#  Rays / points
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=8)
def _rays(h: int, w: int) -> np.ndarray:
    u = np.arange(w, dtype=np.float64) + 0.5
    v = np.arange(h, dtype=np.float64) + 0.5
    phi = (u / w - 0.5) * 2.0 * np.pi
    theta = -(v / h - 0.5) * np.pi
    g_theta, g_phi = np.meshgrid(theta, phi, indexing="ij")
    x = np.cos(g_theta) * np.sin(g_phi)
    y = -np.sin(g_theta)
    z = np.cos(g_theta) * np.cos(g_phi)
    rays = np.stack([x, y, z], axis=-1).astype(np.float32)
    rays.setflags(write=False)
    return rays


def equirect_rays(h: int, w: int) -> np.ndarray:
    """Unit viewing directions, shape ``(H, W, 3)`` float32 (read-only, cached)."""
    return _rays(int(h), int(w))


def depth_to_local_points(depth: np.ndarray) -> np.ndarray:
    """Radial depth ``(..., H, W)`` -> camera-frame points ``(..., H, W, 3)``."""
    depth = np.asarray(depth, dtype=np.float32)
    return depth[..., None] * equirect_rays(*depth.shape[-2:])


def transform_points(poses_c2w: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply per-frame rigid transforms. poses ``(S,4,4)``, pts ``(S,H,W,3)`` -> same shape as pts."""
    poses_c2w = np.asarray(poses_c2w, dtype=np.float32)
    s, h, w, _ = pts.shape
    flat = pts.reshape(s, h * w, 3)
    rt = np.transpose(poses_c2w[:, :3, :3], (0, 2, 1))
    out = np.matmul(flat, rt) + poses_c2w[:, None, :3, 3]
    return out.reshape(s, h, w, 3).astype(np.float32, copy=False)


# --------------------------------------------------------------------------- #
#  SE(3) / rotations
# --------------------------------------------------------------------------- #
def se3_inverse(T: np.ndarray) -> np.ndarray:
    """Closed-form inverse of rigid transforms ``(..., 4, 4)``."""
    T = np.asarray(T)
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Rt = np.swapaxes(R, -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, t)
    out[..., 3, 3] = 1.0
    return out


def project_to_so3(M: np.ndarray) -> np.ndarray:
    """Nearest rotation matrix (chordal mean) of a 3x3 matrix."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def mat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Rotation matrices ``(..., 3, 3)`` -> unit quaternions ``(..., 4)`` ordered (x, y, z, w), w >= 0."""
    R = np.asarray(R, dtype=np.float64)
    batch = R.shape[:-2]
    m = R.reshape(-1, 3, 3)
    n = m.shape[0]
    q = np.zeros((n, 4))
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    for i in range(n):
        a = m[i]
        if tr[i] > 0:
            s = np.sqrt(tr[i] + 1.0) * 2
            q[i] = [(a[2, 1] - a[1, 2]) / s, (a[0, 2] - a[2, 0]) / s, (a[1, 0] - a[0, 1]) / s, 0.25 * s]
        elif a[0, 0] > a[1, 1] and a[0, 0] > a[2, 2]:
            s = np.sqrt(1.0 + a[0, 0] - a[1, 1] - a[2, 2]) * 2
            q[i] = [0.25 * s, (a[0, 1] + a[1, 0]) / s, (a[0, 2] + a[2, 0]) / s, (a[2, 1] - a[1, 2]) / s]
        elif a[1, 1] > a[2, 2]:
            s = np.sqrt(1.0 + a[1, 1] - a[0, 0] - a[2, 2]) * 2
            q[i] = [(a[0, 1] + a[1, 0]) / s, 0.25 * s, (a[1, 2] + a[2, 1]) / s, (a[0, 2] - a[2, 0]) / s]
        else:
            s = np.sqrt(1.0 + a[2, 2] - a[0, 0] - a[1, 1]) * 2
            q[i] = [(a[0, 2] + a[2, 0]) / s, (a[1, 2] + a[2, 1]) / s, 0.25 * s, (a[1, 0] - a[0, 1]) / s]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 3] < 0] *= -1
    return q.reshape(*batch, 4)


def anchor_to_first(
    poses_c2w: np.ndarray, global_points: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Re-express everything in the frame of camera 0 so that ``poses[0] == I``.

    The network treats its inputs as an unordered set and its world frame is arbitrary,
    so this is a pure convention - it does not change the geometry.
    """
    inv0 = se3_inverse(poses_c2w[0].astype(np.float64))
    new = np.einsum("ij,sjk->sik", inv0, poses_c2w.astype(np.float64)).astype(np.float32)
    new[0] = np.eye(4, dtype=np.float32)
    gp = None
    if global_points is not None:
        gp = (global_points @ inv0[:3, :3].T.astype(np.float32)) + inv0[:3, 3].astype(np.float32)
    return new, gp


# --------------------------------------------------------------------------- #
#  Depth post-processing
# --------------------------------------------------------------------------- #
def depth_edge_mask(depth: np.ndarray, rtol: float, valid: Optional[np.ndarray] = None, ksize: int = 3) -> np.ndarray:
    """True where the local (ksize x ksize) depth range exceeds ``rtol * depth`` ("flying pixels").

    Numpy/OpenCV re-implementation of ``panovggt.utils.geometry.depth_edge``.
    """
    d = np.ascontiguousarray(depth, dtype=np.float32)
    big = np.float32(3.0e38)
    ok = np.isfinite(d) & (d > 0) if valid is None else (valid & np.isfinite(d) & (d > 0))
    kernel = np.ones((ksize, ksize), np.uint8)
    out = np.zeros(d.shape, dtype=bool)
    flat = d.reshape(-1, *d.shape[-2:])
    okf = ok.reshape(flat.shape)
    outf = out.reshape(flat.shape)
    for i in range(flat.shape[0]):
        hi = cv2.dilate(np.where(okf[i], flat[i], -big), kernel)
        lo = cv2.erode(np.where(okf[i], flat[i], big), kernel)
        outf[i] = okf[i] & ((hi - lo) > rtol * flat[i])
    return out
