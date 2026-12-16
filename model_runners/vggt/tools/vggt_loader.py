"""Load VGGT-1B from the local file weights/model.pt (never downloads anything), and prepare images for it."""
import os, sys
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "vendor"))          # the pinned copy of facebookresearch/vggt
WEIGHTS = os.path.join(ROOT, "weights", "model.pt")
MODEL_WIDTH = 518                                          # VGGT works on 518-pixel-wide images (37 patches of 14 px)


def pick_device(requested="auto"):
    import torch
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        sys.exit("You asked for the GPU (cuda) but PyTorch cannot see one. Run check_install to see why.")
    return requested


def autocast_dtype(device):
    import torch
    if device != "cuda":
        return None                                        # CPU: plain float32
    major, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float16  # same rule as VGGT's README (RTX 30xx and newer: bf16)


class _EmptyParameters:
    """While active, every new layer parameter is created as an empty placeholder ('meta' tensor, no memory).
    Ordinary computations inside the model's constructor still run normally (the same trick as HuggingFace
    accelerate's init_empty_weights). The real values are attached afterwards from the weights file."""

    def __enter__(self):
        import torch.nn as nn
        self._orig = nn.Module.register_parameter

        def register(module, name, param):
            self._orig(module, name, param)
            if param is not None:
                p = module._parameters[name]
                module._parameters[name] = nn.Parameter(p.to("meta"), requires_grad=p.requires_grad)
        nn.Module.register_parameter = register

    def __exit__(self, *exc):
        import torch.nn as nn
        nn.Module.register_parameter = self._orig


def load_model(device):
    """Build the network with empty parameters, then attach the weights straight from the memory-mapped file.
    A plain load needs ~2 x 5 GB of RAM at once; this needs ~5 GB. If the memory-saving route fails for any
    reason, fall back to the plain route (needs more RAM, always works)."""
    import torch
    from vggt.models.vggt import VGGT
    from vggt.models import aggregator as agg_mod
    if not os.path.isfile(WEIGHTS):
        sys.exit(f"Model weights not found: {WEIGHTS}\nRun:  python tools/download_weights.py   "
                 "(or copy model.pt from https://huggingface.co/facebook/VGGT-1B into the weights folder)")
    try:
        with _EmptyParameters():
            model = VGGT(enable_track=False)               # the tracking head is not used here
    except Exception as e:
        print(f"(memory-saving model build failed: {type(e).__name__}: {e} -> using the plain build)")
        model = VGGT(enable_track=False)
    state = torch.load(WEIGHTS, map_location="cpu", mmap=True, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    unexpected = [k for k in unexpected if not k.startswith("track_head.")]
    if missing or unexpected:
        sys.exit(f"weights/model.pt does not match this VGGT version.\nmissing: {missing[:5]}\nunexpected: {unexpected[:5]}")
    # two constant buffers are not stored in the weights file -> recreate them (they are ImageNet mean/std)
    model.aggregator._resnet_mean = torch.tensor(agg_mod._RESNET_MEAN).view(1, 1, 3, 1, 1)
    model.aggregator._resnet_std = torch.tensor(agg_mod._RESNET_STD).view(1, 1, 3, 1, 1)
    still_meta = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if still_meta:
        sys.exit(f"internal error, tensors without values: {still_meta[:5]}")
    return model.eval().to(device)


def load_images(paths):
    """Same preprocessing as vggt.utils.load_fn.load_and_preprocess_images(mode='crop') for landscape images:
    resize to 518 px wide, height rounded to a multiple of 14. Returns float array (S,3,h,w) in [0,1], sizes."""
    arrays, sizes = [], []
    for p in paths:
        im = Image.open(p)
        if im.mode == "RGBA":                                  # transparent pixels -> white, like VGGT's loader
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); im = Image.alpha_composite(bg, im)
        im = im.convert("RGB")
        W, H = im.size
        if H > W:
            sys.exit(f"{p}: portrait images are not supported by this test script (VGGT would crop them).")
        h = round(H * (MODEL_WIDTH / W) / 14) * 14
        arrays.append(np.asarray(im.resize((MODEL_WIDTH, h), Image.Resampling.BICUBIC), np.float32) / 255.0)
        sizes.append((W, H))
    if len({a.shape for a in arrays}) > 1:
        sys.exit("All images in one run must have the same size and aspect ratio for this script: "
                 + ", ".join(f"{os.path.basename(p)} {s[0]}x{s[1]}" for p, s in zip(paths, sizes)))
    return np.stack(arrays).transpose(0, 3, 1, 2), sizes
