"""Neural-network backend.  ``torch`` is imported lazily, so the rest of the package works without it.

Differences from the reference ``inference.py`` / ``app.py`` loader (behaviour of the *network* is unchanged):

* The reference ``Aggregator`` tries to download DINOv2 weights via ``torch.hub`` / ``requests`` every time a
  model is constructed - even though the checkpoint overwrites them.  That download is skipped here, so
  loading works offline.
* Checkpoints are read with ``torch.load(..., weights_only=True)`` (no arbitrary-code unpickling) unless you
  pass ``trust_checkpoint=True``; they are mapped to CPU first, then the model is moved to the device.
* Missing / unexpected checkpoint keys are reported loudly instead of printing the first five.
"""
from __future__ import annotations

import contextlib
import logging
import sys
import threading
import warnings
from pathlib import Path
from typing import Dict, Optional, Protocol, Tuple

import numpy as np

logger = logging.getLogger("panovggt_api")

DEFAULT_RESOLUTION = (518, 1036)   # (H, W): 37 x 74 patches of 14 px - the high-res training size


class Engine(Protocol):
    """Anything with this interface can drive :class:`~panovggt_api.PanoVGGT` (tests use a fake one)."""

    resolution: Tuple[int, int]
    description: Dict

    def infer(self, frames: np.ndarray) -> Dict[str, Optional[np.ndarray]]:
        """``frames``: (S,H,W,3) uint8 RGB -> ``{"depth": (S,H,W), "camera_poses": (S,4,4), "global_points": (S,H,W,3)|None}``"""


def _ensure_repo_importable() -> None:
    """Make ``import panovggt`` work when this package sits next to it in the repo root."""
    try:
        import panovggt  # noqa: F401
        return
    except ImportError:
        root = Path(__file__).resolve().parents[1]
        if (root / "panovggt" / "__init__.py").exists() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        import panovggt  # noqa: F401  (raise a clear ImportError if it still fails)


@contextlib.contextmanager
def _skip_dinov2_download():
    from panovggt.models import aggregator as agg

    original = agg.Aggregator._try_load_dinov2
    agg.Aggregator._try_load_dinov2 = lambda self, *a, **k: None   # weights come from the checkpoint
    try:
        yield
    finally:
        agg.Aggregator._try_load_dinov2 = original


class TorchEngine:
    def __init__(
        self,
        checkpoint: str,
        device: str = "auto",
        dtype: str = "auto",
        resolution: Tuple[int, int] = DEFAULT_RESOLUTION,
        config: Optional[str] = None,
        global_points: bool = False,
        trust_checkpoint: bool = False,
        strict_load: bool = False,
    ):
        try:
            import torch
        except ImportError as exc:  # pragma: no cover
            raise ImportError("PyTorch is required to run the model: see the install notes in the README.") from exc
        _ensure_repo_importable()
        self._torch = torch
        self._lock = threading.Lock()
        self.resolution = tuple(resolution)
        self.device = self._resolve_device(device)
        self.amp_dtype = self._resolve_dtype(dtype)
        self.has_global_points = bool(global_points)

        model = self._build_model(config, global_points)
        self._load_checkpoint(model, checkpoint, trust_checkpoint, strict_load)
        self.model = model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.description = {
            "checkpoint": str(checkpoint),
            "device": str(self.device),
            "autocast_dtype": "fp32" if self.amp_dtype is None else str(self.amp_dtype).replace("torch.", ""),
            "global_points": self.has_global_points,
            "torch": torch.__version__,
        }

    # ------------------------------------------------------------------ setup
    def _resolve_device(self, device: str):
        torch = self._torch
        if device in (None, "auto"):
            if torch.cuda.is_available():
                return torch.device("cuda")
            warnings.warn("CUDA is not available: running on CPU. Expect it to be very slow and memory hungry "
                          "(use only 1-3 frames).", stacklevel=3)
            return torch.device("cpu")
        dev = torch.device(device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but CUDA is not available (use device='auto' or 'cpu').")
        return dev

    def _resolve_dtype(self, dtype: str):
        torch = self._torch
        if self.device.type != "cuda":
            return None                                   # reference code runs plain fp32 off-GPU
        if dtype == "auto":
            major, _ = torch.cuda.get_device_capability(self.device)
            return torch.bfloat16 if major >= 8 else None  # native bf16 needs Ampere or newer
        table = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}
        if dtype not in table:
            raise ValueError("dtype must be 'auto', 'bf16', 'fp16' or 'fp32'")
        return table[dtype]

    @staticmethod
    def _build_model(config: Optional[str], global_points: bool):
        from panovggt.models.panovggt_model import PanoVGGTModel

        with _skip_dinov2_download():
            if config is None:
                # Class defaults == training/config/default.yaml (the reference eval script also builds it this way).
                return PanoVGGTModel(enable_global_points=global_points)
            from omegaconf import OmegaConf

            cfg = OmegaConf.load(config)
            OmegaConf.resolve(cfg)
            mc = cfg.model
            return PanoVGGTModel(
                img_size=cfg.img_size, patch_size=cfg.patch_size, embed_dim=cfg.embed_dim,
                enable_camera=mc.enable_camera, enable_depth=mc.enable_depth, enable_point=mc.enable_point,
                enable_global_points=global_points,
                aggregator=OmegaConf.to_container(mc.aggregator, resolve=True),
            )

    def _load_checkpoint(self, model, path: str, trust: bool, strict: bool) -> None:
        torch = self._torch
        if not Path(path).is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {path}\n"
                "Download it with PanoVGGT.download_weights() or see the README (model.pt on Hugging Face).")
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:  # noqa: BLE001
            if not trust:
                raise RuntimeError(
                    f"Could not load '{path}' with weights_only=True ({exc}). If you trust this file, "
                    "pass trust_checkpoint=True to allow full unpickling.") from exc
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        for key in ("model_state_dict", "model", "state_dict"):
            if isinstance(ckpt, dict) and key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in ckpt.items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        n_model = len(model.state_dict())
        if len(missing) > 0.5 * n_model:
            raise ValueError(f"'{path}' does not look like a PanoVGGT checkpoint "
                             f"({len(missing)}/{n_model} parameters missing, e.g. {missing[:3]}).")
        if missing:
            msg = (f"{len(missing)} parameter(s) missing from the checkpoint and left at random init, "
                   f"e.g. {missing[:5]}. Outputs may be unreliable.")
            if strict:
                raise RuntimeError(msg)
            warnings.warn(msg, stacklevel=3)
        if unexpected:
            logger.info("%d unexpected checkpoint key(s) ignored (e.g. %s)", len(unexpected), unexpected[:3])

    # ---------------------------------------------------------------- inference
    def _autocast(self):
        if self.device.type == "cuda" and self.amp_dtype is not None:
            return self._torch.amp.autocast("cuda", dtype=self.amp_dtype)
        return contextlib.nullcontext()

    def infer(self, frames: np.ndarray) -> Dict[str, Optional[np.ndarray]]:
        torch = self._torch
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
            raise ValueError(f"frames must be uint8 (S,H,W,3); got {frames.dtype} {frames.shape}")
        with self._lock:
            x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)
            x = x.permute(0, 3, 1, 2).float().div_(255.0).unsqueeze(0).contiguous()   # (1,S,3,H,W) in [0,1]
            try:
                with torch.no_grad(), self._autocast():
                    preds = self.model(x)
            except torch.cuda.OutOfMemoryError as exc:
                raise RuntimeError(
                    f"CUDA out of memory with {frames.shape[0]} frame(s) at {frames.shape[1]}x{frames.shape[2]}. "
                    "Use fewer frames, window_size=..., or a smaller resolution.") from exc
            if preds.get("depth") is None or preds.get("camera_poses") is None:
                raise RuntimeError("Model did not return depth/camera_poses (check enable_* flags in the config).")
            out = {
                "depth": preds["depth"].float()[0, ..., 0].cpu().numpy(),
                "camera_poses": preds["camera_poses"].float()[0].cpu().numpy(),
                "global_points": None,
            }
            if preds.get("global_points") is not None:
                out["global_points"] = preds["global_points"].float()[0].cpu().numpy()
            del preds, x
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        return out
