"""panovggt_api - a small, programmatic front-end for PanoVGGT.

    from panovggt_api import PanoVGGT
    pano = PanoVGGT.load("checkpoints/model.pt")
    res = pano.reconstruct("my_panoramas/")          # or a video file, a list of paths, arrays ...
    res.depth, res.camera_poses, res.point_cloud()
    res.save("out/")

Importing this package does NOT import torch; only ``PanoVGGT.load`` does.
"""
from .frames import VideoSampling, load_frames
from .geometry import depth_to_local_points, equirect_rays, transform_points
from .pipeline import PanoVGGT, reconstruct
from .result import ReconstructionResult, depth_to_color, write_ply
from .stitch import plan_windows, stitch_windows

__all__ = [
    "PanoVGGT", "reconstruct", "ReconstructionResult", "VideoSampling", "load_frames",
    "depth_to_color", "write_ply", "plan_windows", "stitch_windows",
    "equirect_rays", "depth_to_local_points", "transform_points",
]
__version__ = "0.1.0"
