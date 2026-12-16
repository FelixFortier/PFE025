"""Checklist: is everything in place to run VGGT? Each line says PASS / FAIL / WARN and what to do.

Usage:  python tools/check_install.py [--skip-model] [--hash]
    --skip-model   only check packages and GPU (use before the 5 GB weights are downloaded)
    --hash         also verify the weights file's SHA-256 checksum (reads all 5 GB, ~10-60 s)
"""
import argparse, hashlib, importlib, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from download_weights import EXPECTED_SIZE, EXPECTED_SHA256

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
problems = []


def line(status, what, detail=""):
    print(f"[{status:4s}] {what}" + (f"  -> {detail}" if detail else ""), flush=True)
    if status == "FAIL":
        problems.append(what)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-model", action="store_true"); ap.add_argument("--hash", action="store_true")
    a = ap.parse_args()
    v = sys.version_info
    line("PASS" if (3, 10) <= v[:2] <= (3, 13) else "FAIL", f"Python {v.major}.{v.minor}.{v.micro}",
         "" if (3, 10) <= v[:2] <= (3, 13) else "use Python 3.10 - 3.13")
    line("PASS" if ".venv" in sys.prefix else "WARN", f"environment: {sys.prefix}",
         "" if ".venv" in sys.prefix else "not the folder's .venv - run via the .bat / .sh files")
    for mod in ["numpy", "PIL", "einops", "huggingface_hub", "safetensors"]:
        try:
            m = importlib.import_module(mod); line("PASS", f"{mod} {getattr(m, '__version__', '')}")
        except Exception as e:
            line("FAIL", f"{mod} missing", "run the installer again");
    try:
        import torch
        line("PASS", f"torch {torch.__version__}")
    except Exception as e:
        line("FAIL", "torch cannot be imported", f"{type(e).__name__}: {e}"); return finish()
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0); gb = p.total_memory / 1e9
        line("PASS", f"GPU visible to PyTorch: {p.name}, {gb:.1f} GB, compute capability {p.major}.{p.minor}")
        line("PASS" if gb >= 10 else "WARN", "GPU memory",
             "" if gb >= 10 else "under ~10 GB: 2-5 images should fit; many images may not")
        try:
            torch.zeros(1, device="cuda") + 1; line("PASS", "small GPU computation")
        except Exception as e:
            line("FAIL", "GPU computation failed", f"{e} (driver / PyTorch build mismatch? re-run the installer)")
    else:
        built = torch.version.cuda
        line("WARN", "PyTorch does not see a GPU",
             "CPU build installed - re-run installer" if built is None else
             f"PyTorch built for CUDA {built} but no usable GPU/driver found - update the NVIDIA driver")
    try:
        import vggt_loader
        from vggt.models.vggt import VGGT  # noqa: F401
        line("PASS", "VGGT code (vendor/vggt) imports")
    except Exception as e:
        line("FAIL", "VGGT code import", f"{type(e).__name__}: {e}"); return finish()
    if a.skip_model:
        return finish()

    w = vggt_loader.WEIGHTS
    if not os.path.isfile(w):
        line("FAIL", "weights/model.pt missing", "run: python tools/download_weights.py"); return finish()
    size = os.path.getsize(w)
    if EXPECTED_SIZE is None:
        line("WARN", f"weights/model.pt size {size:,} bytes", "no reference size recorded yet")
    else:
        line("PASS" if size == EXPECTED_SIZE else "FAIL", f"weights/model.pt size {size:,} bytes",
             "" if size == EXPECTED_SIZE else f"expected {EXPECTED_SIZE:,} - incomplete or wrong file; download again")
    if a.hash and EXPECTED_SHA256:
        h = hashlib.sha256()
        with open(w, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        ok = h.hexdigest() == EXPECTED_SHA256
        line("PASS" if ok else "FAIL", "weights checksum (SHA-256)", "" if ok else "corrupted file; download again")
    if problems:
        return finish()
    device = vggt_loader.pick_device()
    t0 = time.time()
    model = vggt_loader.load_model(device)
    line("PASS", f"model loaded on {device} in {time.time() - t0:.0f} s")
    # tiny run: 2 synthetic images if present, otherwise 2 random ones
    import glob
    import numpy as np
    paths = sorted(glob.glob(os.path.join(ROOT, "data", "synthetic", "cams2", "images", "*.png")))
    if len(paths) == 2:
        x, _ = vggt_loader.load_images(paths)
    else:
        x = np.random.default_rng(0).random((2, 3, 294, 518), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        dt = vggt_loader.autocast_dtype(device)
        xt = torch.from_numpy(x).to(device)
        if dt is not None:
            with torch.autocast("cuda", dtype=dt):
                out = model(xt)
        else:
            out = model(xt)
    finite = bool(torch.isfinite(out["depth"]).all() and torch.isfinite(out["pose_enc"]).all())
    line("PASS" if finite else "FAIL", f"test run on 2 images: {time.time() - t0:.1f} s",
         "" if finite else "outputs contain NaN/inf - try: --device cpu, then report the GPU model")
    if device == "cuda":
        line("PASS", f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    return finish()


def finish():
    print("\nALL GOOD - you can run the tests." if not problems else f"\n{len(problems)} problem(s): {problems}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
