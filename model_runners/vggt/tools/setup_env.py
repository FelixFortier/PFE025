"""Install the pinned packages into THIS folder's private environment (.venv). Called by install_windows.bat /
install_linux.sh with the .venv's own Python - nothing is installed system-wide.

It reads your NVIDIA driver version (nvidia-smi) and picks the matching PyTorch build:
    driver >= 570  -> CUDA 12.8 build (required for RTX 50xx cards)
    driver >= 528  -> CUDA 12.6 build
    driver >= 452  -> CUDA 11.8 build
    no NVIDIA GPU  -> CPU build (works, slow)
Force a choice with:  python tools/setup_env.py --torch cu126   (cu128 | cu126 | cu118 | cpu)
"""
import argparse, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TORCH_VERSION = "2.7.1"


def nvidia():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if not out:
        return None
    name, drv, mem = [s.strip() for s in out.splitlines()[0].split(",")]
    return name, drv, mem


def pick_build(info):
    if info is None:
        return "cpu"
    major = int(re.match(r"(\d+)", info[1]).group(1))
    if major >= 570:
        return "cu128"
    if major >= 528:
        return "cu126"
    if major >= 452:
        return "cu118"
    sys.exit(f"Your NVIDIA driver {info[1]} is too old for PyTorch {TORCH_VERSION}. Update it from nvidia.com, "
             "or install the CPU build with: python tools/setup_env.py --torch cpu")


def pip(*args):
    cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *args]
    print(">", " ".join(cmd), flush=True)
    if subprocess.run(cmd).returncode != 0:
        sys.exit("pip failed (see the lines above). Common causes: no internet, a company proxy, or antivirus "
                 "blocking downloads. Nothing outside this folder was changed; you can simply run the installer again.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch", choices=["cu128", "cu126", "cu118", "cpu"])
    a = ap.parse_args()
    if not (3, 10) <= sys.version_info[:2] <= (3, 13):
        sys.exit(f"Python {sys.version.split()[0]} is not supported here: use Python 3.10, 3.11, 3.12 or 3.13.")
    if os.path.realpath(sys.prefix) != os.path.realpath(os.path.join(ROOT, ".venv")):
        sys.exit("Run this with the folder's own Python (.venv), e.g. via install_windows.bat - "
                 "this protects your other Python installs.")
    info = nvidia()
    print("GPU:", f"{info[0]} | driver {info[1]} | {info[2]}" if info else "no NVIDIA GPU detected")
    build = a.torch or pick_build(info)
    print(f"PyTorch {TORCH_VERSION} build: {build}")
    pip(f"torch=={TORCH_VERSION}", "--index-url", f"https://download.pytorch.org/whl/{build}")
    pip("-r", os.path.join(ROOT, "requirements.txt"))
    print("\nInstall finished. Next: check_install (it runs automatically from the installer).")


if __name__ == "__main__":
    main()
