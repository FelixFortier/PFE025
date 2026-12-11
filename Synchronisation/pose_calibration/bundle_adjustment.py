"""
bundle_adjustment.py – the 2.6 alignment maths (pipeline_plan.md, decision 2026-12-11). Plain numpy.

Every camera is a centre + a rotation (camera_to_world, OpenCV camera axes). A click is a unit RAY
in its camera's axes (an equirect pixel or an undistorted perspective pixel, converted by the
caller). Bundle adjustment moves every camera except the fixed one, and every point, until the
clicked rays meet; "fit" tape distances fix the size, in metres.

    triangulate             rays from several cameras → the point closest to all of them
    pose_from_rays          one camera's pose from known points and its rays (PnP)
    bundle_adjust           Levenberg-Marquardt, angular residuals, Huber weights; returns the
                            poses, points, the mismatch of every click and each camera's
                            uncertainty (from the covariance: small mismatch ≠ right answer)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

HUBER_THRESHOLD = 3.0        # residuals (in click sigmas) above this count linearly, not squared
MAX_ITERATIONS = 50
DISTANCE_SIGMA_M = 0.01      # a tape distance is trusted to ±1 cm


def rotation_from_vector(w: np.ndarray) -> np.ndarray:
    """Rodrigues: axis × angle (radians) → 3×3 rotation."""
    angle = float(np.linalg.norm(w))
    if angle < 1e-12:
        return np.eye(3)
    k = np.asarray(w, np.float64) / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def rotation_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(a @ b.T) - 1) / 2, -1, 1))))


def triangulate(centres: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """(N,3) ray origins + (N,3) world directions → the point with the least squared distance to
    all the rays (N ≥ 2 rays that are not parallel)."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c, d in zip(np.asarray(centres, np.float64), np.asarray(directions, np.float64)):
        d = d / np.linalg.norm(d)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c
    return np.linalg.solve(A, b)


def ray_angle_deg(directions: np.ndarray) -> float:
    """The widest angle between any two of the rays (small = the point's depth is badly known)."""
    d = np.asarray(directions, np.float64)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    cosines = np.clip(d @ d.T, -1, 1)
    return float(np.degrees(np.arccos(cosines.min())))


def pose_from_rays(points_world: np.ndarray, rays_camera: np.ndarray) -> np.ndarray | None:
    """camera_to_world of a camera that sees known points along these rays (all in front, z > 0),
    or None. SQPnP, then iterative refinement, on normalised image coordinates."""
    rays = np.asarray(rays_camera, np.float64)
    if len(rays) < 4 or np.any(rays[:, 2] <= 1e-6):
        return None
    normalised = (rays[:, :2] / rays[:, 2:3]).reshape(-1, 1, 2)
    objects = np.asarray(points_world, np.float64).reshape(-1, 1, 3)
    ok, rvec, tvec = cv2.solvePnP(objects, normalised, np.eye(3), None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    ok, rvec, tvec = cv2.solvePnP(objects, normalised, np.eye(3), None, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    world_to_camera = cv2.Rodrigues(rvec)[0]
    pose = np.eye(4)
    pose[:3, :3] = world_to_camera.T
    pose[:3, 3] = -world_to_camera.T @ tvec.ravel()
    return pose


@dataclass
class Observation:
    camera: int                  # index into the camera list
    point: int                   # index into the point list
    ray: np.ndarray              # (3,) unit ray in the camera's axes
    radians_per_pixel: float     # the camera's angular size of one pixel at the click (1 px = 1 sigma)


@dataclass
class DistanceConstraint:
    kind: str                    # "cameras" | "points"
    first: int
    second: int
    metres: float


@dataclass
class BundleResult:
    camera_to_world: np.ndarray            # (C,4,4) metres
    points: np.ndarray                     # (P,3) metres
    mismatch_px: np.ndarray                # (O,) angular mismatch of each click, in that camera's pixels
    redundancy: np.ndarray                 # (O,) 0..1: the share of a wrong click that stays visible as mismatch
    standardised_mismatch: np.ndarray      # (O,) mismatch / its expected size (noise·√redundancy); > 3 = suspect
    position_uncertainty_m: np.ndarray     # (C,) 1-sigma, inf when not determined (0 for the fixed camera)
    rotation_uncertainty_deg: np.ndarray   # (C,)
    point_uncertainty_m: np.ndarray        # (P,)
    iterations: int
    converged: bool
    noise_px: float                        # click noise estimated from the mismatch (≥ 1 px assumed)
    warnings: list[str] = field(default_factory=list)
    focal_scale: np.ndarray | None = None  # (C,) found focal length / given one (1 where not free)
    focal_scale_sd: np.ndarray | None = None  # (C,) 1-sigma of that (0 where not free)


def _tangent_bases(rays: np.ndarray) -> np.ndarray:
    """(O,3) unit rays → (O,2,3) two unit vectors perpendicular to each ray."""
    helper = np.where(np.abs(rays[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    e1 = np.cross(rays, helper)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(rays, e1)
    return np.stack([e1, e2], axis=1)


def bundle_adjust(camera_to_world: np.ndarray, points: np.ndarray, observations: list[Observation],
                  distances: list[DistanceConstraint], fixed_camera: int, free_focal: tuple[int, ...] = ()
                  ) -> BundleResult:
    """Every pose except `fixed_camera`, and every point, so that the clicked rays meet and the
    tape distances hold. Start values must already be close (a few degrees) and in metres.
    `free_focal`: perspective cameras whose focal length is adjusted too (one scale each, fx and fy
    together): a ray (x, y, z) from the given focal length becomes (x/s, y/s, z)."""
    poses0 = np.asarray(camera_to_world, np.float64)
    points0 = np.asarray(points, np.float64)
    n_cameras, n_points = len(poses0), len(points0)
    free = [i for i in range(n_cameras) if i != fixed_camera]
    slot = {camera: k for k, camera in enumerate(free)}
    cam = np.array([o.camera for o in observations])
    pnt = np.array([o.point for o in observations])
    rays = np.array([o.ray / np.linalg.norm(o.ray) for o in observations])
    sigma = np.array([o.radians_per_pixel for o in observations])
    focal_slot = {camera: k for k, camera in enumerate(free_focal)}
    focal_of_obs = np.array([focal_slot.get(c, -1) for c in cam])
    focal_start = 6 * len(free) + 3 * n_points
    n_params = focal_start + len(free_focal)

    def observed_rays(x):
        if not free_focal:
            return rays
        scale = np.ones(len(rays))
        mask = focal_of_obs >= 0
        scale[mask] = np.exp(x[focal_start + focal_of_obs[mask]])
        scaled = rays.copy()
        scaled[:, :2] /= scale[:, None]          # perspective rays: z > 0, so (x/s, y/s, z) is a longer lens
        return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)

    def unpack(x):
        rotations = poses0[:, :3, :3].copy()
        centres = poses0[:, :3, 3].copy()
        for camera, k in slot.items():
            rotations[camera] = poses0[camera, :3, :3] @ rotation_from_vector(x[6 * k:6 * k + 3])
            centres[camera] = poses0[camera, :3, 3] + x[6 * k + 3:6 * k + 6]
        return rotations, centres, points0 + x[6 * len(free):focal_start].reshape(n_points, 3)

    def raw_residuals(x):
        rotations, centres, pts = unpack(x)
        in_camera = np.einsum("oji,oj->oi", rotations[cam], pts[pnt] - centres[cam])   # R^T (X - c)
        in_camera /= np.linalg.norm(in_camera, axis=1, keepdims=True)
        bases = _tangent_bases(observed_rays(x))
        angular = np.einsum("okj,oj->ok", bases, in_camera) / sigma[:, None]           # (O,2) in pixels
        tape = [(np.linalg.norm((centres if d.kind == "cameras" else pts)[d.first]
                                - (centres if d.kind == "cameras" else pts)[d.second]) - d.metres) / DISTANCE_SIGMA_M
                for d in distances]
        return angular, np.array(tape)

    def weighted(x, weights):
        angular, tape = raw_residuals(x)
        return np.concatenate([(angular * np.sqrt(weights)[:, None]).ravel(), tape])

    def jacobian(x, weights, f):
        J = np.empty((len(f), n_params))
        for j in range(n_params):
            step = np.zeros(n_params)
            step[j] = 1e-7
            J[:, j] = (weighted(x + step, weights) - f) / 1e-7
        return J

    def huber_weights(x):
        size = np.linalg.norm(raw_residuals(x)[0], axis=1)
        return np.where(size <= HUBER_THRESHOLD, 1.0, HUBER_THRESHOLD / np.maximum(size, 1e-12))

    x = np.zeros(n_params)
    weights = np.ones(len(observations))
    damping, converged, iteration = 1e-3, False, 0
    for iteration in range(1, MAX_ITERATIONS + 1):
        weights = huber_weights(x)
        f = weighted(x, weights)
        J = jacobian(x, weights, f)
        A, g = J.T @ J, J.T @ f
        improved = False
        while damping < 1e8:
            try:
                step = np.linalg.solve(A + damping * np.diag(np.diag(A) + 1e-12), -g)
            except np.linalg.LinAlgError:
                damping *= 10
                continue
            f_new = weighted(x + step, weights)
            if f_new @ f_new < f @ f:
                x, damping, improved = x + step, max(damping * 0.3, 1e-9), True
                break
            damping *= 10
        # settled: no better step, a vanishing one, or a negligible gain (real clicks: the Huber
        # weights shift a hair each round, so the cost never stops moving exactly)
        if not improved or np.linalg.norm(step) < 1e-10 or f @ f - f_new @ f_new < 1e-9 * (f @ f):
            converged = True
            break

    rotations, centres, pts = unpack(x)
    angular, _ = raw_residuals(x)
    mismatch = np.linalg.norm(angular, axis=1)
    weights = huber_weights(x)
    f = weighted(x, weights)
    J = jacobian(x, weights, f)
    dof = len(f) - n_params
    noise = max(1.0, float(np.sqrt(f @ f / dof))) if dof > 0 else 1.0
    position_sd, rotation_sd = np.zeros(n_cameras), np.zeros(n_cameras)
    point_sd = np.full(n_points, np.inf)
    warnings = []
    normal = J.T @ J
    if dof <= 0 or np.linalg.cond(normal) > 1e14:
        position_sd[free], rotation_sd[free] = np.inf, np.inf
        warnings.append("the clicks don't determine every camera and point (too few clicks, or a point/camera "
                        "with too few rays): the uncertainty can't be computed")
        redundancy = np.zeros(len(observations))
    else:
        # leverage of each click, from the geometry alone (no Huber weights): a click whose point is
        # seen by only 2 cameras can be wrong without any mismatch (redundancy ≈ 0)
        ones = np.ones(len(observations))
        J1 = jacobian(x, ones, weighted(x, ones))
        hat = np.einsum("ij,jk,ik->i", J1, np.linalg.inv(J1.T @ J1), J1)
        redundancy = np.clip(1 - hat[:2 * len(observations)].reshape(-1, 2).mean(axis=1), 0, 1)
        covariance = np.linalg.inv(normal) * noise ** 2
        variances = np.diag(covariance)
        for camera, k in slot.items():
            rotation_sd[camera] = float(np.degrees(np.sqrt(variances[6 * k:6 * k + 3].sum())))
            position_sd[camera] = float(np.sqrt(variances[6 * k + 3:6 * k + 6].sum()))
        start = 6 * len(free)
        point_sd = np.sqrt(variances[start:focal_start].reshape(n_points, 3).sum(axis=1))
    if not converged:
        warnings.append(f"the adjustment did not settle in {MAX_ITERATIONS} iterations")
    poses = np.repeat(np.eye(4)[None], n_cameras, axis=0)
    poses[:, :3, :3], poses[:, :3, 3] = rotations, centres
    standardised = mismatch / (noise * np.sqrt(np.maximum(redundancy, 1e-3)))
    focal_scale, focal_sd = np.ones(n_cameras), np.zeros(n_cameras)
    for camera, k in focal_slot.items():
        focal_scale[camera] = float(np.exp(x[focal_start + k]))
        if np.all(np.isfinite(position_sd)):          # the covariance was computed above
            focal_sd[camera] = float(focal_scale[camera] * np.sqrt(variances[focal_start + k]))
        else:
            focal_sd[camera] = np.inf
    return BundleResult(poses, pts, mismatch, redundancy, standardised, position_sd, rotation_sd, point_sd, iteration,
                        converged, noise, warnings, focal_scale, focal_sd)
