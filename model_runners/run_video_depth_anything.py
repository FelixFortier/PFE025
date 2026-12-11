"""Thin runner for Video Depth Anything (metric) on a folder of PNG frames.

Run in the `vda` env with cwd = the Video-Depth-Anything repo root, e.g.:
    python <abs>\\run_video_depth_anything.py --frames-dir <dir> --output <out.npz>
        --checkpoint <abs>\\metric_video_depth_anything_vitl.pth --encoder vitl --input-size 392 --fp16
(vitl / fp16 / 392 is the config that fits the lab A4000 16 GB, E0 2026-12-10.)

Reads PNGs (sorted by name) with np.fromfile + cv2.imdecode (works on non-ASCII paths), BGR->RGB,
uint8 (N,H,W,3); builds the model exactly like the repo's run.py; writes ONLY <output> = npz with key `depths`, float32 (N,H,W), metres.
No resizing, cropping or scaling here. Does not import anything from the PFE025 app.
"""
import argparse
import glob
import os
import sys
import time


def fail(msg, code=2):
    print(f"[vda-runner] ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def log(msg):
    print(f"[vda-runner] {msg}", flush=True)


def read_colour_image(path):
    """Read an image as BGR uint8, like cv2.imread, but also on non-ASCII Windows paths (cv2.imread fails there).
    Returns None if the file cannot be read or decoded."""
    import numpy as np
    import cv2
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# Copied verbatim from the VDA repo's run.py (commit 4f5ae23).
MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
}


def main():
    p = argparse.ArgumentParser(description="Video Depth Anything (metric) on a PNG folder")
    p.add_argument('--frames-dir', required=True)
    p.add_argument('--output', required=True, help='path of the .npz to write')
    p.add_argument('--checkpoint', required=True, help='metric_video_depth_anything_<encoder>.pth')
    p.add_argument('--encoder', required=True, choices=list(MODEL_CONFIGS))
    p.add_argument('--input-size', type=int, required=True, help='multiple of 14, e.g. 518 / 448 / 392')
    p.add_argument('--target-fps', type=float, default=30)
    prec = p.add_mutually_exclusive_group(required=True)
    prec.add_argument('--fp32', action='store_true', help='float32 inference')
    prec.add_argument('--fp16', action='store_true', help='autocast fp16 (the lab A4000 config)')
    a = p.parse_args()

    t0 = time.time()
    log(f"config: encoder={a.encoder} precision={'fp32' if a.fp32 else 'fp16'} input_size={a.input_size} "
        f"target_fps={a.target_fps}")
    if a.input_size < 14 or a.input_size % 14:
        fail(f"--input-size must be a positive multiple of 14, got {a.input_size}")
    if not a.output.lower().endswith('.npz'):
        fail(f"--output must end with .npz: {a.output}")
    if not os.path.isfile(a.checkpoint):
        fail(f"checkpoint not found: {a.checkpoint}")
    if 'metric' not in os.path.basename(a.checkpoint).lower():
        fail(f"checkpoint is not a metric VDA checkpoint: {a.checkpoint}")
    if a.encoder not in os.path.basename(a.checkpoint):
        fail(f"--encoder {a.encoder} does not match checkpoint name {os.path.basename(a.checkpoint)}")
    if not os.path.isdir(a.frames_dir):
        fail(f"frames dir not found: {a.frames_dir}")
    files = sorted(glob.glob(os.path.join(a.frames_dir, '*.png')))
    if not files:
        fail(f"no .png files in {a.frames_dir}")

    import numpy as np
    import cv2
    import torch
    # This script lives outside the VDA repo, so Python puts ITS folder on sys.path, not the cwd.
    # The contract is cwd = VDA repo root: make that importable (same as running the repo's run.py).
    sys.path.insert(0, os.getcwd())
    try:
        from video_depth_anything.video_depth import VideoDepthAnything
    except ImportError as e:
        fail(f"cannot import video_depth_anything (cwd must be the VDA repo root; cwd={os.getcwd()}): {e}")
    if not torch.cuda.is_available():
        fail("CUDA is not available in this environment")
    # Free VRAM before anything of ours is on the GPU (the desktop and other programs already use some).
    # Measured after the CUDA context exists, so the context itself is not counted against us.
    torch.cuda.init()
    free_bytes_at_start, total_bytes = torch.cuda.mem_get_info()
    free_gb_at_start = free_bytes_at_start / 1e9
    total_gb = total_bytes / 1e9
    log(f"GPU memory free at start: {free_gb_at_start:.2f} GB of {total_gb:.2f} GB")

    log(f"reading {len(files)} frames from {a.frames_dir}")
    first = read_colour_image(files[0])
    if first is None:
        fail(f"cannot read {files[0]}")
    h, w = first.shape[:2]
    frames = np.empty((len(files), h, w, 3), dtype=np.uint8)
    for i, f in enumerate(files):
        img = first if i == 0 else read_colour_image(f)
        if img is None:
            fail(f"cannot read {f}")
        if img.shape[:2] != (h, w):
            fail(f"mixed frame sizes: {files[0]} is {w}x{h}, {f} is {img.shape[1]}x{img.shape[0]}")
        frames[i] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    log(f"frames: {frames.shape} {frames.dtype} ({time.time() - t0:.1f}s)")

    log(f"loading {a.encoder} metric model from {a.checkpoint}")
    model = VideoDepthAnything(**MODEL_CONFIGS[a.encoder], metric=True)
    model.load_state_dict(torch.load(a.checkpoint, map_location='cpu'), strict=True)
    model = model.to('cuda').eval()

    t1 = time.time()
    torch.cuda.reset_peak_memory_stats()
    try:
        depths, _ = model.infer_video_depth(frames, a.target_fps, input_size=a.input_size,
                                            device='cuda', fp32=a.fp32)
    except torch.cuda.OutOfMemoryError as e:
        fail(f"CUDA out of memory ({a.encoder}, {'fp32' if a.fp32 else 'fp16'}): {e}", code=3)
    dt = time.time() - t1
    peak_allocated_gb = torch.cuda.max_memory_allocated() / 1e9
    # Reserved = what torch actually took from the driver (allocated + its cache). This is the amount
    # that must fit in the free VRAM; past it, Windows silently spills into shared system memory.
    peak_reserved_gb = torch.cuda.max_memory_reserved() / 1e9
    log(f"inference: {dt:.1f}s, {dt / len(files):.3f} s/frame, "
        f"torch.cuda.max_memory_allocated {peak_allocated_gb:.2f} GB, "
        f"max_memory_reserved {peak_reserved_gb:.2f} GB "
        f"(free at start {free_gb_at_start:.2f} GB, GPU total {total_gb:.2f} GB)")
    if peak_reserved_gb > free_gb_at_start:
        log(f"WARNING: peak reserved GPU memory {peak_reserved_gb:.2f} GB exceeds the "
            f"{free_gb_at_start:.2f} GB free at start: the driver spilled into shared system memory "
            "(Windows sysmem fallback); this config does not fit in VRAM and runs much slower")

    depths = np.asarray(depths, dtype=np.float32)
    if depths.shape != (len(files), h, w):
        fail(f"unexpected output shape {depths.shape}, expected {(len(files), h, w)}")
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    np.savez(a.output, depths=depths)  # uncompressed: compressing float depth is slow and saves little
    log(f"wrote {a.output} depths {depths.shape} float32, "
        f"min {depths.min():.3f} max {depths.max():.3f} m ({time.time() - t0:.1f}s total)")


if __name__ == '__main__':
    main()
