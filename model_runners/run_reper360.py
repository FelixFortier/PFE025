"""Thin runner for RePer360 (metric) on a flat folder of 2:1 PNG panoramas.

Run in the `reper360` env with cwd = the RePer360 repo root:
    python <abs>\\run_reper360.py --frames-dir <dir> --output-dir <dir>
        --checkpoint <abs>\\matterport_metric_depth.pth --encoder vitl --input-size 504 --fp16

With --fp32: same computation as the repo's run.py (bit-identical output). --fp16 wraps infer_image in
torch.autocast(fp16): ~1.7x faster on the A4000 (E0: 0.52 vs 0.87 s/frame), median 0.04% difference from run.py.
Does not import anything from the PFE025 app.
Otherwise the same as run.py (--depth-type metric --save-numpy): model built and loaded the same way,
BGR image passed straight to model.infer_image (it converts to RGB itself). Differences, all I/O:
  - reads with np.fromfile + cv2.imdecode (same pixels as cv2.imread, but works on non-ASCII paths);
  - reads only *.png directly inside --frames-dir (no recursive glob; subfolders are ignored, not crashed on);
  - writes ONLY <stem>_raw_depth_meter.npy (float32, values 0..1, metres = 10 x value); no preview png;
  - checks every frame is a 2:1 panorama before loading the model.
"""
import argparse
import glob
import os
import sys
import time


def fail(msg, code=2):
    print(f"[reper360-runner] ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def log(msg):
    print(f"[reper360-runner] {msg}", flush=True)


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


def main():
    p = argparse.ArgumentParser(description="RePer360 metric depth on a flat folder of 2:1 PNG panoramas")
    p.add_argument('--frames-dir', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--encoder', required=True, choices=['vits', 'vitb', 'vitl', 'vitg'])
    p.add_argument('--input-size', type=int, required=True)
    prec = p.add_mutually_exclusive_group(required=True)
    prec.add_argument('--fp32', action='store_true', help='float32, bit-identical to run.py')
    prec.add_argument('--fp16', action='store_true', help='fp16 autocast: ~1.7x faster, ~0.04%% median difference')
    a = p.parse_args()
    t0 = time.time()
    log(f"config: encoder={a.encoder} input_size={a.input_size} precision={'fp32' if a.fp32 else 'fp16'}")

    if not os.path.isfile(a.checkpoint):
        fail(f"checkpoint not found: {a.checkpoint}")
    if not os.path.isdir(a.frames_dir):
        fail(f"frames dir not found: {a.frames_dir}")
    files = sorted(f for f in glob.glob(os.path.join(a.frames_dir, '*.png')) if os.path.isfile(f))
    if not files:
        fail(f"no .png files in {a.frames_dir}")

    import numpy as np
    import cv2
    import torch
    sys.path.insert(0, os.getcwd())  # cwd = RePer360 repo root (this script lives outside it)
    try:
        from network import build_reper360_model
        from util.checkpoint import load_model_checkpoint
    except ImportError as e:
        fail(f"cannot import RePer360 (cwd must be the RePer360 repo root; cwd={os.getcwd()}): {e}")
    if not torch.cuda.is_available():
        fail("CUDA is not available in this environment")

    images = []
    for f in files:
        img = read_colour_image(f)
        if img is None:
            fail(f"cannot read {f}")
        h, w = img.shape[:2]
        if w != 2 * h:
            fail(f"not a 2:1 panorama: {f} is {w}x{h}")
        images.append(img)
    log(f"read {len(images)} panoramas ({time.time() - t0:.1f}s)")

    # Same as run.py: max_depth=20 is run.py's default (unused at inference).
    model = build_reper360_model(encoder=a.encoder, max_depth=20)
    load_model_checkpoint(model, a.checkpoint, strict=True)
    model = model.to('cuda').eval()
    log(f"model loaded ({time.time() - t0:.1f}s)")

    os.makedirs(a.output_dir, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    for f, img in zip(files, images):
        with torch.autocast('cuda', dtype=torch.float16, enabled=a.fp16):
            depth = model.infer_image(img, a.input_size)
        if not np.isfinite(depth).all():
            fail(f"non-finite depth in {f}", code=4)
        out = os.path.join(a.output_dir, os.path.splitext(os.path.basename(f))[0] + '_raw_depth_meter.npy')
        np.save(out, depth.astype(np.float32))
    dt = time.time() - t1
    log(f"inference: {dt:.1f}s, {dt / len(files):.3f} s/frame, "
        f"torch.cuda.max_memory_allocated {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    log(f"wrote {len(files)} .npy to {a.output_dir} ({time.time() - t0:.1f}s total)")


if __name__ == '__main__':
    main()
