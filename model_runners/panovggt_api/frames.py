"""Turn "a series of pictures or a video" into a model-ready uint8 RGB tensor (numpy only).

Accepted ``source`` values
--------------------------
* a directory                      -> every image inside, natural-sorted (``img2`` < ``img10``)
* a video file (.mp4 .mov ...)     -> frames sampled with :class:`VideoSampling`
* a single image file / a glob     -> ``"shots/*.jpg"``
* a list / tuple of image paths, ``PIL.Image`` or HxWx3 arrays (RGB)
* an ``(S, H, W, 3)`` or ``(H, W, 3)`` numpy array (RGB, uint8 or float in [0, 1])

Every frame is resized to the model resolution (default 518 x 1036, i.e. 2:1 equirectangular).
Non-2:1 inputs are *stretched*, exactly like the reference ``inference.py`` / ``app.py`` do.
"""
from __future__ import annotations

import glob
import logging
import os
import re
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger("panovggt_api")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

PathLike = Union[str, os.PathLike]


@dataclass
class VideoSampling:
    """How to pick frames from a video.

    ``every_n`` (frame step) wins over ``fps`` (target sampling rate). ``max_frames`` uniformly
    thins the selection afterwards. ``start`` / ``end`` are in seconds.
    """

    fps: Optional[float] = 1.0
    every_n: Optional[int] = None
    start: float = 0.0
    end: Optional[float] = None
    max_frames: Optional[int] = None


@dataclass
class LoadedFrames:
    frames: np.ndarray                      # (S, H, W, 3) uint8 RGB at model resolution
    names: List[str]
    sources: List[str]
    original_sizes: List[Tuple[int, int]]   # (h, w) before resizing
    masks: Optional[np.ndarray] = None      # (S, H, W) bool, True = valid
    timestamps: Optional[List[float]] = None  # seconds (video only)
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
#  small helpers
# --------------------------------------------------------------------------- #
def natural_key(path: PathLike):
    s = os.fspath(path).lower()
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def uniform_subsample(items: Sequence, max_items: Optional[int]) -> list:
    """Keep ``max_items`` evenly spaced elements (first and last always kept)."""
    items = list(items)
    if not max_items or len(items) <= max_items:
        return items
    if max_items == 1:
        return [items[len(items) // 2]]
    pick = np.linspace(0, len(items) - 1, max_items).round().astype(int)
    return [items[i] for i in pick]


def read_image_rgb(path: PathLike) -> np.ndarray:
    """Unicode-safe image read -> HxWx3 uint8 RGB (alpha dropped, 16-bit -> 8-bit)."""
    path = os.fspath(path)
    data = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if bgr is None:  # formats OpenCV cannot decode: fall back to Pillow
        try:
            from PIL import Image

            with Image.open(path) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
        except Exception as exc:  # noqa: BLE001
            raise IOError(f"Cannot read image: {path}") from exc
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def write_image_rgb(path: PathLike, rgb: np.ndarray) -> None:
    """Unicode-safe image write (RGB or grayscale uint8). Raises on failure.

    ``cv2.imwrite`` silently fails on Windows for paths with non-ASCII characters,
    so encode in memory and write the bytes with numpy instead.
    """
    path = os.fspath(path)
    ext = os.path.splitext(path)[1] or ".png"
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if (rgb.ndim == 3 and rgb.shape[-1] == 3) else rgb
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"Cannot encode image as '{ext}': {path}")
    buf.tofile(path)


def _as_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"Expected an HxWx3 image array, got shape {arr.shape}")
    arr = arr[..., :3]
    if arr.dtype == np.uint8:
        return arr
    a = arr.astype(np.float32)
    if a.size and a.max() <= 1.0:
        a = a * 255.0
    return np.clip(a + 0.5, 0, 255).astype(np.uint8)


def resize_rgb(img: np.ndarray, h: int, w: int) -> np.ndarray:
    oh, ow = img.shape[:2]
    if (oh, ow) == (h, w):
        return img
    if ow >= w and oh >= h:
        interp = cv2.INTER_AREA          # proper anti-aliasing when shrinking
    elif ow <= w and oh <= h:
        interp = cv2.INTER_CUBIC         # INTER_AREA degenerates to nearest when enlarging
    else:
        interp = cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interp)


# --------------------------------------------------------------------------- #
#  source expansion
# --------------------------------------------------------------------------- #
def _is_pathlike(x) -> bool:
    return isinstance(x, (str, os.PathLike))


def _expand_source(source):
    """-> ("video", Path) | ("images", [Path | ndarray, ...])"""
    if _is_pathlike(source):
        p = Path(os.fspath(source))
        if p.is_dir():
            files = sorted((f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS), key=natural_key)
            if not files:
                raise FileNotFoundError(f"No images ({sorted(IMAGE_EXTS)}) found in directory: {p}")
            return "images", files
        if p.is_file():
            ext = p.suffix.lower()
            if ext in VIDEO_EXTS:
                return "video", p
            if ext in IMAGE_EXTS:
                return "images", [p]
            raise ValueError(f"Unsupported file type '{ext}': {p}")
        s = os.fspath(source)
        if any(c in s for c in "*?["):
            files = sorted((Path(f) for f in glob.glob(s) if Path(f).suffix.lower() in IMAGE_EXTS), key=natural_key)
            if not files:
                raise FileNotFoundError(f"Glob matched no images: {s}")
            return "images", files
        raise FileNotFoundError(f"Path does not exist: {s}")

    if isinstance(source, np.ndarray):
        arr = source[None] if source.ndim == 3 else source
        if arr.ndim != 4 or arr.shape[-1] not in (3, 4):
            raise ValueError(f"Array input must be (S,H,W,3) or (H,W,3); got {source.shape}")
        return "images", [arr[i] for i in range(arr.shape[0])]

    if isinstance(source, (list, tuple)):
        if not source:
            raise ValueError("Empty input list")
        items: list = []
        for it in source:
            if _is_pathlike(it):
                p = Path(os.fspath(it))
                if p.suffix.lower() in VIDEO_EXTS:
                    raise ValueError(
                        "A video must be passed on its own (it is its own sequence). "
                        "Use reconstruct_many([...]) to process several videos."
                    )
                if p.is_dir():
                    raise ValueError(f"Directories cannot be nested inside a list: {p}")
                if not p.is_file():
                    raise FileNotFoundError(f"Image not found: {p}")
                items.append(p)
            elif isinstance(it, np.ndarray):
                items.append(it)
            elif hasattr(it, "convert") and hasattr(it, "size"):  # PIL.Image
                items.append(np.asarray(it.convert("RGB")))
            else:
                raise TypeError(f"Unsupported list element of type {type(it).__name__}")
        return "images", items

    if hasattr(source, "convert") and hasattr(source, "size"):  # single PIL image
        return "images", [np.asarray(source.convert("RGB"))]

    raise TypeError(f"Unsupported source type: {type(source).__name__}")


def _unique(names: List[str]) -> List[str]:
    seen: dict = {}
    out = []
    for n in names:
        if n in seen:
            seen[n] += 1
            out.append(f"{n}_{seen[n]}")
        else:
            seen[n] = 0
            out.append(n)
    return out


# --------------------------------------------------------------------------- #
#  video
# --------------------------------------------------------------------------- #
def select_video_indices(n_total: int, native_fps: float, s: VideoSampling) -> Optional[List[int]]:
    """Frame indices to read, or ``None`` if the container does not report a usable length."""
    if n_total <= 0:
        return None
    fps = native_fps if native_fps and native_fps > 0 else 0.0
    first = max(0, int(round(s.start * fps))) if fps else 0
    last = n_total if s.end is None or not fps else min(n_total, int(round(s.end * fps)))
    if s.every_n:
        step = max(1, int(s.every_n))
    elif s.fps and fps:
        step = max(1, int(round(fps / s.fps)))
    else:
        step = 1
    return uniform_subsample(list(range(first, last, step)), s.max_frames)


def _read_video(path: Path, s: VideoSampling, h: int, w: int, aspect_flag: dict):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        hint = ""
        if not str(path).isascii():
            hint = (" (OpenCV on Windows often cannot open video paths with non-ASCII characters; "
                    "rename or move the file to a plain-ASCII path)")
        raise IOError(f"Cannot open video: {path}{hint}")
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        wanted = select_video_indices(n_total, native_fps, s)
        if wanted is not None:
            want = set(wanted)
            stop_after = max(want) if want else -1
        else:  # unknown length: keep every candidate frame, thin afterwards
            step = max(1, int(s.every_n)) if s.every_n else (
                max(1, int(round(native_fps / s.fps))) if (s.fps and native_fps) else 1)
            want = None
            stop_after = None
        frames, idxs, orig = [], [], []
        i = 0
        while stop_after is None or i <= stop_after:
            if not cap.grab():
                break
            take = (i in want) if want is not None else (
                i % step == 0 and (not native_fps or i / native_fps >= s.start)
                and (s.end is None or not native_fps or i / native_fps < s.end))
            if take:
                ok, bgr = cap.retrieve()
                if ok:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    orig.append(rgb.shape[:2])
                    _check_aspect(rgb.shape[0], rgb.shape[1], aspect_flag)
                    frames.append(resize_rgb(rgb, h, w))
                    idxs.append(i)
            i += 1
    finally:
        cap.release()
    if wanted is None and s.max_frames and len(frames) > s.max_frames:
        keep = uniform_subsample(list(range(len(frames))), s.max_frames)
        frames = [frames[k] for k in keep]
        idxs = [idxs[k] for k in keep]
        orig = [orig[k] for k in keep]
    if not frames:
        raise ValueError(f"No frames could be read from {path} with sampling {s}")
    ts = [k / native_fps for k in idxs] if native_fps else None
    return frames, idxs, orig, ts


# --------------------------------------------------------------------------- #
#  masks
# --------------------------------------------------------------------------- #
def _read_mask(m, h: int, w: int) -> Optional[np.ndarray]:
    """Mask -> (h, w) bool, True = valid. Black (all channels 0) = invalid, like inference.py."""
    if m is None:
        return None
    if _is_pathlike(m):
        data = np.fromfile(os.fspath(m), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
        if img is None:
            raise IOError(f"Cannot read mask: {m}")
        arr = img
    else:
        arr = np.asarray(m)
    if arr.ndim == 3:
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        valid = np.any(arr > 0, axis=-1)
    else:
        valid = arr > 0 if arr.dtype != bool else arr
    valid = valid.astype(np.uint8)
    if valid.shape != (h, w):
        valid = cv2.resize(valid, (w, h), interpolation=cv2.INTER_NEAREST)
    return valid.astype(bool)


def _resolve_masks(masks, names: List[str], n: int, h: int, w: int, is_video: bool) -> Optional[np.ndarray]:
    if masks is None:
        return None
    # one mask for everything (e.g. the tripod / photographer region of a 360 video)
    if _is_pathlike(masks) and Path(os.fspath(masks)).is_file():
        single = _read_mask(masks, h, w)
        return np.broadcast_to(single, (n, h, w)).copy()
    if _is_pathlike(masks) and Path(os.fspath(masks)).is_dir():
        if is_video:
            raise ValueError("A mask directory cannot be matched to video frames; pass one mask image instead.")
        lookup = {}
        for p in Path(os.fspath(masks)).iterdir():
            if p.suffix.lower() in IMAGE_EXTS:
                stem = p.stem
                for suf in ("_mask", "-mask", "_Mask", "-Mask"):
                    if stem.endswith(suf):
                        stem = stem[: -len(suf)]
                        break
                lookup[stem] = p
        out = np.ones((n, h, w), dtype=bool)
        missing = []
        for i, nm in enumerate(names):
            p = lookup.get(nm)
            if p is None:
                missing.append(nm)
            else:
                out[i] = _read_mask(p, h, w)
        if missing:
            logger.warning("No mask found for %d frame(s) (treated as fully valid): %s", len(missing), missing[:5])
        return out
    if isinstance(masks, np.ndarray):
        if masks.ndim == 2 or (masks.ndim == 3 and masks.shape[-1] in (1, 3, 4) and masks.shape[0] != n):
            single = _read_mask(masks, h, w)
            return np.broadcast_to(single, (n, h, w)).copy()
        if masks.ndim in (3, 4) and masks.shape[0] == n:
            return np.stack([_read_mask(masks[i], h, w) for i in range(n)])
        raise ValueError(f"Mask array shape {masks.shape} does not match {n} frames")
    if isinstance(masks, (list, tuple)):
        if len(masks) != n:
            raise ValueError(f"Got {len(masks)} masks for {n} frames")
        return np.stack([
            np.ones((h, w), bool) if m is None else _read_mask(m, h, w) for m in masks
        ])
    raise TypeError(f"Unsupported masks type: {type(masks).__name__}")


# --------------------------------------------------------------------------- #
#  public entry point
# --------------------------------------------------------------------------- #
def _check_aspect(oh: int, ow: int, flag: dict) -> None:
    ratio = ow / max(oh, 1)
    if abs(ratio - 2.0) > 0.05 and not flag.get("warned"):
        flag["warned"] = True
        msg = (
            f"Input is {ow}x{oh} (aspect {ratio:.2f}:1), not 2:1. Full 360x180 equirectangular images are "
            "expected; non-2:1 frames are stretched to 2:1 (as the reference scripts do). "
            "This is only correct if the image is a 2:1 panorama that was re-encoded at another aspect."
        )
        if flag.get("strict"):
            raise ValueError(msg)
        warnings.warn(msg, stacklevel=4)


def load_frames(
    source,
    resolution: Tuple[int, int] = (518, 1036),
    video: Optional[VideoSampling] = None,
    every_n: Optional[int] = None,
    max_frames: Optional[int] = None,
    masks=None,
    strict_aspect: bool = False,
) -> LoadedFrames:
    h, w = resolution
    if h % 14 or w % 14:
        raise ValueError(f"resolution must be a multiple of the patch size 14, got {resolution}")
    video = video or VideoSampling()
    kind, payload = _expand_source(source)
    flag = {"strict": strict_aspect}

    if kind == "video":
        if max_frames and video.max_frames is None:
            video = replace(video, max_frames=max_frames)
        frames, idxs, orig, ts = _read_video(payload, video, h, w, flag)
        names = [f"{payload.stem}_{k:06d}" for k in idxs]
        sources = [f"{payload}#frame={k}" for k in idxs]
        is_video = True
    else:
        items = payload
        if every_n and every_n > 1:
            items = items[::every_n]
        items = uniform_subsample(items, max_frames)
        frames, orig, names, sources = [], [], [], []
        for i, it in enumerate(items):
            if isinstance(it, Path):
                rgb = read_image_rgb(it)
                names.append(it.stem)
                sources.append(str(it))
            else:
                rgb = _as_uint8_rgb(it)
                names.append(f"frame_{i:04d}")
                sources.append(f"<array {i}>")
            orig.append(rgb.shape[:2])
            _check_aspect(rgb.shape[0], rgb.shape[1], flag)
            frames.append(resize_rgb(rgb, h, w))
        ts = None
        is_video = False

    names = _unique(names)
    arr = np.stack(frames).astype(np.uint8, copy=False)
    m = _resolve_masks(masks, names, len(frames), h, w, is_video)
    logger.info("Loaded %d frame(s) -> %s", len(frames), arr.shape)
    return LoadedFrames(arr, names, sources, [tuple(o) for o in orig], m, ts)
