"""check_install.py – is everything PFE025 needs installed? One line per piece, then a summary.

    python install/check_install.py           files, programs, versions (seconds)
    python install/check_install.py --deep    also starts each model environment: PyTorch + CUDA (about 1 min)

Reads install/manifest.json (what should be there) and Synchronisation/config.json (where the app
looks). Standard library only, so any Python 3.10+ can run it. Exit code 1 if something is missing.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
VSWHERE = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
APP_MODULES = {"PyQt5": "PyQt5", "numpy": "numpy", "cv2": "opencv-python", "av": "av",
               "NDIlib": "ndi-python", "pyqtgraph": "pyqtgraph", "ntplib": "ntplib"}
MIN_DRIVER = 570                      # CUDA 12.8 (DAP, VGGT environments)


def resolve(path: str) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT / path


ISOLATED = {**os.environ, "PYTHONNOUSERSITE": "1"}        # as the models run: no personal site-packages


def run(command: list[str], timeout: float = 30, env: dict | None = None) -> tuple[int, str]:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=env)
        return result.returncode, (result.stdout + result.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        return -1, str(error)


class Report:
    def __init__(self):
        self.problems, self.warnings = 0, 0

    def ok(self, what: str, detail: str = "") -> None:
        print(f"  OK       {what}" + (f"  ({detail})" if detail else ""))

    def missing(self, what: str, fix: str) -> None:
        self.problems += 1
        print(f"  MISSING  {what}\n           -> {fix}")

    def warn(self, what: str, note: str) -> None:
        self.warnings += 1
        print(f"  WARNING  {what}\n           -> {note}")


def check_programs(manifest: dict, report: Report) -> None:
    print("Programs")
    for program in manifest["programs"]:
        command = program["command"]
        found = VSWHERE.is_file() if command == "vswhere" else shutil.which(command) is not None
        if command == "vswhere" and found:
            code, out = run([str(VSWHERE), "-latest", "-products", "*", "-requires",
                             "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "displayName"])
            found = code == 0 and bool(out)
            detail = out
        elif command == "nvidia-smi" and found:
            code, out = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
            detail = out.splitlines()[0] if code == 0 and out else "no GPU answered"
            driver = detail.split(",")[1].strip() if detail.count(",") >= 2 else "0"
            if int(driver.split(".")[0] or 0) < MIN_DRIVER:
                report.warn(f"{program['name']}: {detail}", f"driver {MIN_DRIVER}+ needed for CUDA 12.8; update: {program['get']}")
                continue
        elif command == "py" and found:
            code, out = run(["py", f"-{manifest['app']['python']}", "--version"])
            found, detail = code == 0, out
        else:
            detail = ""
        if found:
            report.ok(program["name"], detail)
        elif command == "vswhere":
            report.warn(program["name"], f"{program['why']}; not needed if TMIV is already built. Get: {program['get']}")
        else:
            report.missing(program["name"], f"{program['why']}. Install: {program['get']}")


def check_app(manifest: dict, report: Report) -> None:
    print(f"App (this Python: {sys.version.split()[0]})")
    wanted = manifest["app"]["python"]
    if not sys.version.startswith(wanted + "."):
        report.warn(f"running on Python {sys.version.split()[0]}",
                    f"the app needs {wanted}: run this check with .venv\\Scripts\\python.exe to test the app packages")
        return
    missing = [package for module, package in APP_MODULES.items() if importlib.util.find_spec(module) is None]
    if missing:
        report.missing(f"app packages {missing}", "run install\\setup.ps1, or: python -m pip install -r Synchronisation\\requirements.txt")
    else:
        report.ok("app packages", ", ".join(APP_MODULES.values()))


def check_repositories(manifest: dict, report: Report) -> None:
    print("Model and TMIV code")
    for repository in manifest["repositories"]:
        folder = resolve(repository["folder"])
        if not folder.is_dir():
            report.missing(f"{repository['name']}: {repository['folder']}", "run install\\setup.ps1")
            continue
        code, head = run(["git", "-C", str(folder), "rev-parse", "HEAD"])
        if code == 0 and head != repository["commit"]:
            report.warn(f"{repository['name']} is at {head[:7]}", f"the validated version is {repository['commit'][:7]}")
        else:
            report.ok(repository["name"], repository["commit"][:7])
        overlay = repository.get("overlay")
        if overlay and not (folder / overlay["to"]).is_dir():
            report.missing(f"{repository['name']}: {overlay['to']}", "run install\\setup.ps1 (copies it from " + overlay["from"] + ")")


def check_weights(manifest: dict, report: Report) -> None:
    print("Model weights")
    for weight in manifest["weights"]:
        path = resolve(weight["file"])
        if not path.is_file():
            report.missing(f"{weight['name']}: {weight['file']}", f"run install\\setup.ps1 (downloads {weight['bytes'] / 1e9:.1f} GB)")
        elif path.stat().st_size != weight["bytes"]:
            report.missing(f"{weight['name']}: wrong size {path.stat().st_size} (expected {weight['bytes']})",
                           "incomplete download: run install\\setup.ps1 again (it resumes)")
        else:
            report.ok(weight["name"], f"{weight['bytes'] / 1e9:.1f} GB")


def check_config(report: Report, deep: bool) -> None:
    print("Paths in Synchronisation/config.json")
    config = json.loads((PROJECT / "Synchronisation" / "config.json").read_text(encoding="utf-8"))
    for key, entry in (config.get("model_environments") or {}).items():
        paths = {name: resolve(entry[name]) for name in ("python_executable", "repository_folder", "checkpoint_path")}
        absent = [f"{name} {entry[name]}" for name, path in paths.items() if not path.exists()]
        if absent:
            report.missing(f"model {key}: " + "; ".join(absent), "run install\\setup.ps1")
            continue
        if not deep:
            report.ok(f"model {key}")
            continue
        code, out = run([str(paths["python_executable"]), "-c",
                         "import torch; print('TORCH', torch.__version__, 'CUDA' if torch.cuda.is_available() else 'NO CUDA')"],
                        timeout=180, env=ISOLATED)
        line = next((l[6:] for l in out.splitlines() if l.startswith("TORCH ")), "")      # other lines: library warnings
        broken_code, broken = run([str(paths["python_executable"]), "-m", "pip", "check"], timeout=120, env=ISOLATED)
        if broken_code != 0:
            report.missing(f"model {key}: {broken.splitlines()[0][:110]}",
                           "packages missing: run install\\setup.ps1 -UpdateEnvironments")
            continue
        if code != 0 or "NO CUDA" in line:
            report.missing(f"model {key}: PyTorch {line or 'did not start'}", "check the NVIDIA driver, or rerun install\\setup.ps1")
        else:
            report.ok(f"model {key}", f"torch {line}")
    tmiv = config.get("tmiv") or {}
    programs = {key: resolve(path) for key, path in tmiv.items() if key.endswith("_exe")}
    bin_folder = next(iter(programs.values())).parent if programs else None
    extra = {"vvencFFapp": bin_folder / "vvencFFapp.exe", "TMIV configs": bin_folder.parent / "share" / "config"} if bin_folder else {}
    absent = [name for name, path in {**programs, **extra}.items() if not path.exists()]
    if absent or not programs:
        report.missing(f"TMIV programs {absent or 'not set'}", "run install\\setup.ps1 (builds TMIV, needs Visual Studio 2022)")
    else:
        report.ok("TMIV programs", str(bin_folder.relative_to(PROJECT)) if bin_folder.is_relative_to(PROJECT) else str(bin_folder))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--deep", action="store_true", help="also start each model environment (PyTorch, CUDA)")
    args = parser.parse_args()
    manifest = json.loads((PROJECT / "install" / "manifest.json").read_text(encoding="utf-8"))
    report = Report()
    check_programs(manifest, report)
    check_app(manifest, report)
    check_repositories(manifest, report)
    check_weights(manifest, report)
    check_config(report, args.deep)
    print(f"\n{'READY' if not report.problems else 'NOT READY'}: {report.problems} missing, {report.warnings} warning(s)")
    return 1 if report.problems else 0


if __name__ == "__main__":
    sys.exit(main())
