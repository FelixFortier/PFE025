"""tmiv_synthetic_test.py – 5.6.1: our camera conventions through the REAL TmivRenderer.

A box room with a colour pattern fixed to the world is seen by a panorama (A) and a tilted
perspective camera (B), each made with OUR conventions (OpenCV poses, our ERP / pinhole rays,
radial / planar depth). The camera json comes from tmiv_conventions. TMIV renders B from A
alone; the render must match B's own image. A wrong axis, Euler order, ERP direction,
principal point or depth level formula moves or warps the picture and the match collapses,
which the test also shows by rendering with a pose that is 3° off.
Run once per TMIV build (and in tests when PFE_TMIV=1).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from shared.camera_rig import CameraRigEntry, DepthReference
from shared.external_tool_runner import ExternalToolRunner
from shared.geometry import unproject_erp, unproject_perspective
from shared.image_preparation import ImagePreparationRecord
from tmiv.tmiv_conventions import build_sequence_config, build_tmiv_camera, depth_to_tmiv_levels, rotation_from_euler
from tmiv.tmiv_tools import TmivToolPaths

ROOM_MIN, ROOM_MAX = np.array([-4.0, -3.0, -1.4]), np.array([5.0, 3.5, 1.6])     # world metres (x fwd, y left, z up)
CONTENT = "S01"
RENDER_CONFIG = {
    "CullerMethod": "NoCuller", "NoCuller": {}, "RendererMethod": "Renderer",
    "DepthQualityAssessorMethod": "DepthQualityAssessor", "DepthQualityAssessor": {"blendingFactor": 0.03, "maxOutlierRatio": 0.001},
    "Renderer": {"Inpainter": {}, "InpainterMethod": "Inpainter", "SynthesizerMethod": "ViewWeightingSynthesizer",
                 "ViewWeightingSynthesizer": {"angularScaling": 1.5, "blendingFactor": 0.03,
                                              "edgeBlurringBlockSize": 5, "edgeBlurringDepthThreshold": 0.04,
                                              "filterReprojectedPrunedDepthMaps": {"dilateCount": 5, "erodeCount": 5},
                                              "filteringPass": 1, "minimalWeight": 2.5, "overloadFactor": 2.0,
                                              "stretchFactor": 100.0},
                 "ViewingSpaceController": {}, "ViewingSpaceControllerMethod": "ViewingSpaceController"},
    "inputDirectory": ".", "outputDirectory": ".",
    "inputSequenceConfigPathFmt": "sequences/{1}.json", "inputViewportParamsPathFmt": "sequences/{1}.json",
    "inputTexturePathFmt": "{1}/{3}_texture_{4}x{5}_{6}.yuv", "inputGeometryPathFmt": "{1}/{3}_depth_{4}x{5}_{6}.yuv",
    "inputPoseTracePathFmt": "pose_traces/{1}{3}.csv",
    "outputViewportTexturePathFmt": "render/{1}_{4}_tex_{5}x{6}_{7}.yuv",
}


def opencv_pose(position, yaw=0.0, pitch=0.0, roll=0.0) -> np.ndarray:
    """camera_to_world with OpenCV camera axes, from a TMIV-style heading (degrees)."""
    from tmiv.tmiv_conventions import OPENCV_FROM_TMIV
    pose = np.eye(4)
    pose[:3, :3] = rotation_from_euler(yaw, pitch, roll) @ OPENCV_FROM_TMIV.T
    pose[:3, 3] = position
    return pose


def make_entry(camera_id, projection, size, pose, intrinsics=None) -> CameraRigEntry:
    record = ImagePreparationRecord(camera_id, size, None, (0, 0, *size), size, 1.0, 1.0, False, [])
    return CameraRigEntry(camera_id, camera_id, projection, "", size, size, intrinsics,
                          (90.0, -90.0) if projection != "perspective" else None, pose,
                          DepthReference(None, "", 0, "", record, 1.0, 0, 0), None, None)


def render_view(entry: CameraRigEntry) -> tuple[np.ndarray, np.ndarray]:
    """Our conventions → (BGR image, depth: radial for ERP, planar for perspective)."""
    width, height = entry.texture_resolution
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    uv = np.stack([u.ravel(), v.ravel()], 1)
    rays = unproject_perspective(uv, entry.intrinsics) if entry.projection == "perspective" else unproject_erp(uv, width, height)
    world_rays = rays @ entry.camera_to_world[:3, :3].T
    centre = entry.camera_to_world[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        steps = np.where(world_rays > 0, (ROOM_MAX - centre) / world_rays, (ROOM_MIN - centre) / world_rays)
    t = np.min(np.where(np.isfinite(steps) & (steps > 0), steps, np.inf), axis=1)
    points = centre + world_rays * t[:, None]
    colour = np.stack([np.sin(2 * np.pi * points[:, 0] / 0.9), np.sin(2 * np.pi * points[:, 1] / 0.7),
                       np.sin(2 * np.pi * points[:, 2] / 0.5)], 1)
    image = (128 + 100 * colour).reshape(height, width, 3).astype(np.uint8)
    return image, t.reshape(height, width)          # t = radial for unit rays, z for z = 1 rays


def write_yuv(path: Path, bgr: np.ndarray | None = None, levels: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if bgr is not None:
        cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).tofile(str(path))
    else:
        h, w = levels.shape
        chroma = np.full((h // 2) * (w // 2) * 2, 32768, np.uint16)
        np.concatenate([levels.ravel(), chroma]).astype("<u2").tofile(str(path))


def read_luma(path: Path, width: int, height: int) -> np.ndarray:
    """Y plane of a yuv420p (8 bit) or yuv420p10le file as uint8 (the name says which)."""
    if path.stem.endswith("10le"):
        return (np.fromfile(str(path), "<u2")[:width * height].reshape(height, width) >> 2).astype(np.uint8)
    return np.fromfile(str(path), np.uint8)[:width * height].reshape(height, width)


def luma_psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    error = np.mean((a[mask].astype(float) - b[mask].astype(float)) ** 2)
    return float(10 * np.log10(255 ** 2 / max(error, 1e-9)))


@dataclass
class SyntheticTmivResult:
    psnr_correct_db: float
    psnr_wrong_pose_db: float
    covered: float
    passed: bool
    message: str


def run_synthetic_tmiv_test(tools: TmivToolPaths, folder: Path, runner: ExternalToolRunner | None = None,
                            wrong_yaw_deg: float = 3.0) -> SyntheticTmivResult:
    folder = Path(folder).resolve()
    runner = runner or ExternalToolRunner()
    a = make_entry("pano", "equirect", (1024, 512), opencv_pose([0, 0, 0], 10, 0, 0))
    b = make_entry("pinhole", "perspective", (640, 360), opencv_pose([0.4, -0.3, 0.1], 25, -8, 4),
                   {"fx": 420.0, "fy": 410.0, "cx": 333.3, "cy": 171.7})
    near = 0.5
    truth = {}
    for entry in (a, b):
        image, depth = render_view(entry)
        truth[entry.camera_id] = image
        w, h = entry.texture_resolution
        write_yuv(folder / CONTENT / f"{entry.camera_id}_texture_{w}x{h}_yuv420p.yuv", bgr=image)
        write_yuv(folder / CONTENT / f"{entry.camera_id}_depth_{w}x{h}_yuv420p16le.yuv",
                  levels=depth_to_tmiv_levels(depth, np.ones_like(depth, bool), near))

    results = {}
    for label, entry_b in (("correct", b), ("wrong", make_entry("pinhole", "perspective", (640, 360),
                                                               opencv_pose([0.4, -0.3, 0.1], 25 + wrong_yaw_deg, -8, 4),
                                                               b.intrinsics))):
        cameras = [build_tmiv_camera(a, near)[0], build_tmiv_camera(entry_b, near)[0]]
        sequence = build_sequence_config(cameras, 30, 1, CONTENT)
        sequence["sourceCameraNames"] = ["pano"]                       # render the pinhole from the panorama only
        sequence["sourceCameraIds"] = [0]
        (folder / "sequences").mkdir(parents=True, exist_ok=True)
        (folder / "sequences" / f"{CONTENT}.json").write_text(json.dumps(sequence, indent=2), encoding="utf-8")
        (folder / "render.json").write_text(json.dumps(RENDER_CONFIG, indent=2), encoding="utf-8")
        for old in (folder / "render").glob("*.yuv"):
            old.unlink()
        lines = []
        code = runner.run([str(tools.renderer), "-c", str(folder / "render.json"),
                           "-p", "inputDirectory", str(folder), "-p", "outputDirectory", str(folder),
                           "-p", "configDirectory", str(folder),       # TMIV reads sequences/ relative to it
                           "-s", CONTENT, "-n", "1", "-N", "1", "-f", "0", "-r", "R0", "-v", "pinhole"],
                          on_output_line=lines.append, working_folder=folder)
        outputs = list((folder / "render").glob(f"{CONTENT}_pinhole_tex_640x360_*.yuv"))
        if code != 0 or len(outputs) != 1:
            raise RuntimeError(f"TmivRenderer failed ({code}): " + " | ".join(lines[-5:]))
        luma = read_luma(outputs[0], 640, 360)
        expected = cv2.cvtColor(truth["pinhole"], cv2.COLOR_BGR2YUV_I420)[:360]
        covered = luma > 0
        results[label] = (luma_psnr(luma, expected, covered), float(covered.mean()))
    psnr, covered = results["correct"]
    passed = psnr > 30 and covered > 0.9 and results["wrong"][0] < psnr - 6
    return SyntheticTmivResult(psnr, results["wrong"][0], covered, passed,
                               f"{'PASS' if passed else 'FAIL'}: render vs truth {psnr:.1f} dB on {100 * covered:.0f} % "
                               f"of the view; with the pose {wrong_yaw_deg:g}° off {results['wrong'][0]:.1f} dB")
