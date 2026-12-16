"""High-level API: ``PanoVGGT.load(...)`` then ``.reconstruct(images_or_video)``."""
from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional, Tuple

import numpy as np

from .engine import DEFAULT_RESOLUTION, Engine
from .frames import VideoSampling, load_frames
from .geometry import anchor_to_first
from .result import ReconstructionResult
from .stitch import plan_windows, stitch_windows

logger = logging.getLogger("panovggt_api")

HF_REPO = "YijingGuo/PanoVGGT"          # from the repository README
TRAINED_FRAMES_PER_SEQUENCE = 12        # training/config/default_dataset.yaml: img_nums [2, 12]


class PanoVGGT:
    """Feed-forward panoramic 3D reconstruction.

    >>> pano = PanoVGGT.load("checkpoints/model.pt")
    >>> res = pano.reconstruct("examples/yutomms_zeroshot")        # folder of equirectangular images
    >>> res = pano.reconstruct("walk.mp4", fps=1, max_frames=12)   # a video
    >>> res.depth, res.camera_poses                                # (S,H,W) radial depth, (S,4,4) c2w
    >>> res.save("out/")                                           # npz, poses, depth PNGs, point cloud PLY
    """

    def __init__(self, engine: Engine):
        self.engine = engine

    # ------------------------------------------------------------------ constructors
    @classmethod
    def load(
        cls,
        checkpoint: str,
        *,
        device: str = "auto",
        dtype: str = "auto",
        resolution: Tuple[int, int] = DEFAULT_RESOLUTION,
        config: Optional[str] = None,
        global_points: bool = False,
        trust_checkpoint: bool = False,
        strict_load: bool = False,
    ) -> "PanoVGGT":
        """Build the network and load weights.

        Args:
            checkpoint: path to ``model.pt`` (high-res, recommended) or ``model_lowres.pt``.
            device: ``"auto"`` | ``"cuda"`` | ``"cuda:1"`` | ``"cpu"``.
            dtype: ``"auto"`` (bf16 on Ampere+ GPUs, else fp32) | ``"bf16"`` | ``"fp16"`` | ``"fp32"``.
            resolution: ``(H, W)`` fed to the network, multiples of 14. Default 518x1036 (the high-res size).
            config: optional ``training/config/*.yaml`` (default: built-in defaults, which are identical).
            global_points: also build/run the optional "global points" head (extra memory/time).
            trust_checkpoint: allow full pickle loading if ``weights_only`` loading fails.
            strict_load: raise (instead of warn) if the checkpoint lacks parameters the model has.
        """
        from .engine import TorchEngine

        return cls(TorchEngine(checkpoint, device, dtype, resolution, config, global_points,
                               trust_checkpoint, strict_load))

    @classmethod
    def download_weights(cls, dest_dir: str = "checkpoints", lowres: bool = False) -> str:
        """Fetch ``model.pt`` (or ``model_lowres.pt``) from Hugging Face with ``huggingface_hub``; returns the path."""
        from huggingface_hub import hf_hub_download

        fname = "model_lowres.pt" if lowres else "model.pt"
        return hf_hub_download(repo_id=HF_REPO, filename=fname, local_dir=dest_dir)

    @classmethod
    def from_hub(cls, lowres: bool = False, dest_dir: str = "checkpoints", **load_kwargs) -> "PanoVGGT":
        return cls.load(cls.download_weights(dest_dir, lowres), **load_kwargs)

    # ------------------------------------------------------------------ main entry
    def reconstruct(
        self,
        source,
        *,
        masks=None,
        fps: Optional[float] = 1.0,
        every_n: Optional[int] = None,
        start: float = 0.0,
        end: Optional[float] = None,
        max_frames: Optional[int] = None,
        window_size: Optional[int] = None,
        window_overlap: int = 2,
        anchor: Optional[str] = "first",
        strict_aspect: bool = False,
        keep_images: bool = True,
    ) -> ReconstructionResult:
        """Reconstruct one scene from a set of equirectangular images or from one video.

        Args:
            source: folder / image list / glob / ``(S,H,W,3)`` array / video file (see ``frames.py``).
            masks: optional validity masks (black = invalid): a folder (matched by file stem, ``_mask``
                suffix allowed), a list, an ``(S,H,W)`` array, or ONE image/array applied to every frame
                (e.g. the tripod area of a 360 video). Masks only filter outputs; the network never sees them.
            fps / every_n / start / end: video sampling (``every_n`` also thins image lists).
            max_frames: uniformly thin to at most this many frames (images and videos).
            window_size / window_overlap: run in overlapping windows of ``window_size`` frames and merge them
                (see ``stitch.py``). Default ``None`` = one forward pass over all frames (the reference behaviour).
                The network was trained on 2-12 frames per sequence; for longer inputs ``window_size=8..12`` is
                a sensible starting point.
            anchor: ``"first"`` (default) re-expresses everything in the first frame's camera frame
                (``camera_poses[0] == I``); ``None`` keeps the network's raw (arbitrary) world frame.
            strict_aspect: raise instead of warn when inputs are not 2:1.
            keep_images: keep the resized RGB frames in the result (needed for coloured point clouds).
        """
        t0 = time.time()
        res = tuple(self.engine.resolution)
        lf = load_frames(source, res, VideoSampling(fps=fps, every_n=every_n, start=start, end=end),
                         every_n=every_n, max_frames=max_frames, masks=masks, strict_aspect=strict_aspect)
        n = len(lf.names)
        t_load = time.time() - t0

        if window_size is None and n > TRAINED_FRAMES_PER_SEQUENCE:
            logger.warning(
                "%d frames in a single pass; the network was trained with 2-%d frames per sequence. "
                "Consider window_size=%d (merged automatically) or max_frames=%d.",
                n, TRAINED_FRAMES_PER_SEQUENCE, TRAINED_FRAMES_PER_SEQUENCE, TRAINED_FRAMES_PER_SEQUENCE)
        wins = plan_windows(n, window_size, window_overlap)

        t1 = time.time()
        depths, poses, gps = [], [], []
        for k, (a, b) in enumerate(wins):
            logger.info("Inference window %d/%d: frames [%d, %d)", k + 1, len(wins), a, b)
            out = self.engine.infer(lf.frames[a:b])
            depths.append(np.asarray(out["depth"], np.float32))
            poses.append(np.asarray(out["camera_poses"], np.float32))
            gps.append(None if out.get("global_points") is None else np.asarray(out["global_points"], np.float32))
        t_infer = time.time() - t1

        diag = []
        if len(wins) == 1:
            depth, pose, gp = depths[0], poses[0], gps[0]
        else:
            depth, pose, gp, diag = stitch_windows(wins, depths, poses, gps if all(g is not None for g in gps) else None)
            for k, d in enumerate(diag, 1):
                if d["scale_spread"] > 0.1 or d["rot_spread_deg"] > 10:
                    logger.warning("Window %d/previous alignment is loose (scale spread %.2f, rotation spread %.1f deg); "
                                   "try a larger window_overlap.", k, d["scale_spread"], d["rot_spread_deg"])

        if anchor == "first":
            pose, gp = anchor_to_first(pose, gp)
        elif anchor is not None:
            raise ValueError("anchor must be 'first' or None")

        meta: Dict = {
            "engine": getattr(self.engine, "description", {}),
            "resolution": list(res),
            "n_frames": n,
            "windows": [list(w) for w in wins],
            "stitch": diag,
            "anchor": anchor,
            "sources": lf.sources,
            "original_sizes": [list(s) for s in lf.original_sizes],
            "timestamps": lf.timestamps,
            "applied_scale": 1.0,
            "units": "arbitrary (non-metric); depth is radial distance along the viewing ray",
            "timing_s": {"load_frames": round(t_load, 3), "inference": round(t_infer, 3),
                         "total": round(time.time() - t0, 3)},
        }
        return ReconstructionResult(
            names=lf.names, depth=depth.astype(np.float32, copy=False), camera_poses=pose.astype(np.float32, copy=False),
            images=lf.frames if keep_images else None, masks=lf.masks, global_points=gp, meta=meta,
        )

    # ------------------------------------------------------------------ batches
    def reconstruct_many(
        self,
        sources: Iterable,
        *,
        output_dir: Optional[str] = None,
        save_kwargs: Optional[dict] = None,
        names: Optional[Iterable[str]] = None,
        **reconstruct_kwargs,
    ) -> Iterator[Tuple[str, ReconstructionResult]]:
        """Process several independent sequences (e.g. several videos or folders), one result each.

        Yields ``(sequence_name, result)`` as soon as each one is done.  If ``output_dir`` is given every
        result is also saved to ``output_dir/<sequence_name>/`` (``save_kwargs`` -> ``result.save``).
        """
        names = list(names) if names is not None else None
        used = set()
        for i, src in enumerate(sources):
            if names is not None:
                nm = names[i]
            elif isinstance(src, (str, os.PathLike)):
                p = Path(os.fspath(src))
                nm = p.stem if p.is_file() else (p.name or f"sequence_{i:03d}")
                nm = re.sub(r"[^\w.\-]+", "_", nm) or f"sequence_{i:03d}"
            else:
                nm = f"sequence_{i:03d}"
            while nm in used:
                nm += f"_{i}"
            used.add(nm)
            res = self.reconstruct(src, **reconstruct_kwargs)
            if output_dir:
                res.save(os.path.join(output_dir, nm), **(save_kwargs or {}))
            yield nm, res


# --------------------------------------------------------------------------- #
#  one-liner convenience with a process-wide model cache
# --------------------------------------------------------------------------- #
_CACHE: Dict[tuple, PanoVGGT] = {}


def reconstruct(source, checkpoint: str, *, device: str = "auto", dtype: str = "auto",
                global_points: bool = False, **kwargs) -> ReconstructionResult:
    """``reconstruct("folder_or_video", "checkpoints/model.pt")`` - loads the model once per process."""
    key = (os.path.abspath(checkpoint), device, dtype, global_points)
    if key not in _CACHE:
        _CACHE[key] = PanoVGGT.load(checkpoint, device=device, dtype=dtype, global_points=global_points)
    return _CACHE[key].reconstruct(source, **kwargs)
