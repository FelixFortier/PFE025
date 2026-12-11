"""The install layout: config.json, install/manifest.json and the files they name agree with each other."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from models.model_environment import load_model_environments
from shared.install_paths import PROJECT_FOLDER, resolve
from tmiv.tmiv_tools import TmivToolPaths

CONFIG = json.loads((PROJECT_FOLDER / "Synchronisation" / "config.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((PROJECT_FOLDER / "install" / "manifest.json").read_text(encoding="utf-8"))


def test_relative_paths_are_read_from_the_project_folder():
    assert (PROJECT_FOLDER / "INSTALL.md").is_file()
    assert resolve("external/DAP") == PROJECT_FOLDER / "external" / "DAP"
    assert resolve("C:/elsewhere/x.exe") == Path("C:/elsewhere/x.exe")
    environment = load_model_environments({"model_environments": {"m": {
        "python_executable": "external/envs/m/python.exe", "repository_folder": "external/M", "checkpoint_path": "w.pt"}}})["m"]
    assert environment.repository_folder == PROJECT_FOLDER / "external" / "M"
    assert TmivToolPaths.from_config({"tmiv": {"encoder_exe": "external/tmiv/bin/TmivEncoder.exe"}}).encoder.is_absolute()


def test_config_has_no_pc_specific_paths():
    sections = json.dumps([CONFIG.get("model_environments"), CONFIG.get("tmiv")])
    assert "C:/" not in sections and "C:\\\\" not in sections, "absolute path in config.json: use a path relative to PFE025"


def test_every_config_checkpoint_is_a_manifest_download():
    downloads = {weight["file"] for weight in MANIFEST["weights"]}
    checkpoints = {entry["checkpoint_path"] for entry in CONFIG["model_environments"].values()}
    assert checkpoints == downloads, f"config {sorted(checkpoints - downloads)} vs manifest {sorted(downloads - checkpoints)}"


def test_every_config_python_and_folder_comes_from_the_manifest():
    environments = {f"{env['folder']}/python.exe" for env in MANIFEST["environments"]}
    folders = {repo["folder"] for repo in MANIFEST["repositories"]} | {"model_runners/vggt"}
    for key, entry in CONFIG["model_environments"].items():
        assert entry["python_executable"] in environments, f"{key}: python not installed by setup.ps1"
        assert entry["repository_folder"] in folders, f"{key}: code folder not installed by setup.ps1"


def test_files_the_manifest_names_are_in_the_repo():
    named = [MANIFEST["app"]["requirements"]] + [env["requirements"] for env in MANIFEST["environments"]]
    named += [repo["patch"] for repo in MANIFEST["repositories"] if repo.get("patch")]
    named += [repo["overlay"]["from"] for repo in MANIFEST["repositories"] if repo.get("overlay")]
    absent = [name for name in named if not (PROJECT_FOLDER / name).exists()]
    assert not absent, f"missing in the repo: {absent}"
    assert all(len(repo["commit"]) == 40 for repo in MANIFEST["repositories"]), "use full commit hashes (git fetch needs them)"


def test_requirements_are_pinned():
    files = [PROJECT_FOLDER / "Synchronisation" / "requirements.txt"]
    files += [PROJECT_FOLDER / env["requirements"] for env in MANIFEST["environments"]]
    for path in files:
        packages = [l for l in path.read_text(encoding="utf-8").splitlines() if l and not l.startswith(("#", "-"))]
        loose = [p for p in packages if "==" not in p]
        assert packages and not loose, f"{path.name}: not pinned: {loose}"
    assert "ndlib" not in files[0].read_text(encoding="utf-8")


@pytest.mark.parametrize("repository", [r for r in MANIFEST["repositories"] if r.get("patch")], ids=lambda r: r["name"])
def test_patches_are_applied_in_the_installed_code(repository):
    folder = resolve(repository["folder"])
    if not (folder / ".git").exists():
        pytest.skip(f"{repository['folder']} not installed")
    check = subprocess.run(["git", "-C", str(folder), "apply", "--reverse", "--check", str(PROJECT_FOLDER / repository["patch"])],
                           capture_output=True, text=True)
    assert check.returncode == 0, f"{repository['patch']} is not applied in {repository['folder']}: {check.stderr[:200]}"


def test_check_install_runs_and_names_every_piece():
    result = subprocess.run([sys.executable, str(PROJECT_FOLDER / "install" / "check_install.py")],
                            capture_output=True, text=True, timeout=120)
    lines = result.stdout
    for name in [w["name"] for w in MANIFEST["weights"]] + [r["name"] for r in MANIFEST["repositories"]]:
        assert name in lines, f"check_install.py does not report {name}"
    assert ("READY" in lines.splitlines()[-1]), lines[-300:]
