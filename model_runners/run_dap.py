"""Thin runner for DAP (Depth Any Panoramas) on a flat folder of 2:1 PNG panoramas.

Run in the `dap` env with cwd = the DAP repo root (DAP loads its DINOv3 code from a relative path):
    python <abs>\\run_dap.py --frames-dir <dir> --output-dir <dir>
        --checkpoint <abs>\\model.pth --input-height 512 --fp16
(512x1024 + fp16 is the lab A4000 config, DAP test 2026-12-10: 0.12 s/frame, 3.3 GB.)

Model built and loaded like the repo's test/infer.py (networks.models.make on config/infer.yaml's model section, keys not
in the model dropped); the input is prepared like the repo's datasets/*.py + test/eval.py (the path the published
results use): resize with INTER_CUBIC to (2*height x height), RGB/255, ImageNet mean/std.
(The repo's test/infer.py skips the mean/std step and gives ~6-8 % smaller depths: not used.)
Keep --input-height fixed: the depth scale depends on it (1024 gives ~15-20 % smaller depths than 512).
Differences from infer.py, all I/O:
  - reads only *.png directly inside --frames-dir (subfolders ignored), with np.fromfile + cv2.imdecode (non-ASCII paths);
  - checks every frame is a 2:1 panorama before loading the model;
  - writes ONLY <stem>_dap_raw.npy: float32 (height, 2*height) at the model grid, raw 0..1,
    metres = 100 x value, RADIAL distance. No preview png, no use of DAP's pred_mask (it flags nothing indoors).
Does not import anything from the PFE025 app.
"""
import argparse
import glob
import os
import sys
import time


def fail(msg, code=2):
    print(f"[dap-runner] ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def log(msg):
    print(f"[dap-runner] {msg}", flush=True)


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


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def main():
    p = argparse.ArgumentParser(description="DAP metric panorama depth on a flat folder of 2:1 PNG panoramas")
    p.add_argument('--frames-dir', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--checkpoint', required=True, help='DAP model.pth')
    p.add_argument('--input-height', type=int, required=True, help='model input height (width = 2x); 512 = trained size')
    prec = p.add_mutually_exclusive_group(required=True)
    prec.add_argument('--fp32', action='store_true', help='float32 inference')
    prec.add_argument('--fp16', action='store_true', help='fp16 autocast (the lab A4000 config; ~0.2 %% median difference)')
    a = p.parse_args()
    t0 = time.time()
    log(f"config: input={2 * a.input_height}x{a.input_height} precision={'fp32' if a.fp32 else 'fp16'}")

    if a.input_height < 16 or a.input_height % 16:
        fail(f"--input-height must be a positive multiple of 16, got {a.input_height}")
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
    import yaml
    sys.path.insert(0, os.getcwd())  # cwd = DAP repo root (this script lives outside it)
    try:
        from networks.models import make
    except ImportError as e:
        fail(f"cannot import DAP (cwd must be the DAP repo root; cwd={os.getcwd()}): {e}")
    if not torch.cuda.is_available():
        fail("CUDA is not available in this environment")
    # Free VRAM before anything of ours is on the GPU, measured after the CUDA context exists.
    torch.cuda.init()
    free_bytes_at_start, total_bytes = torch.cuda.mem_get_info()
    free_gb_at_start, total_gb = free_bytes_at_start / 1e9, total_bytes / 1e9
    log(f"GPU memory free at start: {free_gb_at_start:.2f} GB of {total_gb:.2f} GB")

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

    with open(os.path.join('config', 'infer.yaml'), encoding='utf-8') as cfg:
        model_config = yaml.safe_load(cfg)['model']
    model = make(model_config)
    state = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    state = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in state.items()}
    model_keys = set(model.state_dict().keys())
    result = model.load_state_dict({k: v for k, v in state.items() if k in model_keys}, strict=False)
    if result.missing_keys:
        fail(f"{len(result.missing_keys)} model weights missing from the checkpoint, e.g. {result.missing_keys[:3]}")
    model = model.to('cuda').eval()
    log(f"model loaded ({time.time() - t0:.1f}s)")

    mean = np.array(IMAGENET_MEAN, np.float32)
    std = np.array(IMAGENET_STD, np.float32)
    os.makedirs(a.output_dir, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    for f, img in zip(files, images):
        resized = cv2.resize(img, (2 * a.input_height, a.input_height), interpolation=cv2.INTER_CUBIC)
        rgb = (cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - mean) / std
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0).to('cuda')
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=a.fp16):
            depth = model(tensor)['pred_depth'][0, 0].float().cpu().numpy()
        if not np.isfinite(depth).all():
            fail(f"non-finite depth in {f}", code=4)
        out = os.path.join(a.output_dir, os.path.splitext(os.path.basename(f))[0] + '_dap_raw.npy')
        np.save(out, depth.astype(np.float32))
    dt = time.time() - t1
    peak_reserved_gb = torch.cuda.max_memory_reserved() / 1e9
    log(f"inference: {dt:.1f}s, {dt / len(files):.3f} s/frame, "
        f"torch.cuda.max_memory_allocated {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, "
        f"max_memory_reserved {peak_reserved_gb:.2f} GB (free at start {free_gb_at_start:.2f} GB)")
    if peak_reserved_gb > free_gb_at_start:
        log(f"WARNING: peak reserved GPU memory {peak_reserved_gb:.2f} GB exceeds the "
            f"{free_gb_at_start:.2f} GB free at start: the driver spilled into shared system memory "
            "(Windows sysmem fallback); this config does not fit in VRAM and runs much slower")
    log(f"wrote {len(files)} .npy to {a.output_dir} ({time.time() - t0:.1f}s total)")


if __name__ == '__main__':
    main()
