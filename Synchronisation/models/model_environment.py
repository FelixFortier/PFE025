"""
model_environment.py – where each model's Python environment, code and weights are
(config.json "model_environments"), and a quick file check before a run.

The models run with their env's python.exe directly (not `conda run`, which mangles
multi-line arguments and can hold the output back until the end). For a conda env the
folders `conda activate` would add to PATH are prepended, so the env's DLLs load.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from shared.install_paths import resolve

CONDA_PATH_FOLDERS = ("", "Library/mingw-w64/bin", "Library/usr/bin", "Library/bin", "Scripts", "bin")


@dataclass(frozen=True)
class ModelEnvironmentSettings:
    model_name: str
    python_executable: Path
    repository_folder: Path
    checkpoint_path: Path
    conda_env_name: str | None = None

    @property
    def environment_folder(self) -> Path:
        """The env root: the folder of python.exe (conda), or the venv above Scripts/."""
        folder = self.python_executable.parent
        return folder.parent if folder.name.lower() == "scripts" else folder

    def command_prefix(self) -> list[str]:
        return [str(self.python_executable)]

    def extra_environment(self) -> dict[str, str]:
        """PATH entries to prepend (only the ones that exist), as `conda activate` would."""
        folders = [self.environment_folder / sub for sub in CONDA_PATH_FOLDERS]
        existing = [str(folder) for folder in folders if folder.is_dir()]
        # PYTHONNOUSERSITE: only the env's own packages, not the user's personal site-packages
        # (shared by every env of the same Python version; install/setup.ps1 installs the same way).
        return {"PYTHONNOUSERSITE": "1", **({"PATH": ";".join(existing)} if existing else {})}


@dataclass
class EnvironmentCheckResult:
    ok: bool
    messages: list[str] = field(default_factory=list)


def load_model_environments(config: dict, warnings: list[str] | None = None) -> dict[str, ModelEnvironmentSettings]:
    """config["model_environments"] → settings by model key ("panovggt", "vggt", "dap", "video_depth_anything")."""
    warnings = [] if warnings is None else warnings
    environments = {}
    for key, entry in (config.get("model_environments") or {}).items():
        missing = [name for name in ("python_executable", "repository_folder", "checkpoint_path") if not entry.get(name)]
        if missing:
            warnings.append(f"model_environments.{key}: missing {', '.join(missing)}: model unavailable")
            continue
        environments[key] = ModelEnvironmentSettings(
            model_name=entry.get("model_name") or key,
            python_executable=resolve(entry["python_executable"]),
            repository_folder=resolve(entry["repository_folder"]),
            checkpoint_path=resolve(entry["checkpoint_path"]),
            conda_env_name=entry.get("conda_env_name"))
    return environments


def check_model_environment(settings: ModelEnvironmentSettings,
                            required_files: list[Path] = ()) -> EnvironmentCheckResult:
    """File checks only; nothing is launched (the runners themselves report GPU memory and
    missing checkpoint keys). `required_files`: e.g. the model's runner script."""
    messages = []
    checks = [("python", settings.python_executable, Path.is_file),
              ("repository folder", settings.repository_folder, Path.is_dir),
              ("checkpoint", settings.checkpoint_path, Path.is_file)]
    checks += [("required file", Path(path), Path.is_file) for path in required_files]
    for label, path, exists in checks:
        if not exists(path):
            messages.append(f"{settings.model_name}: {label} not found: {path}")
    return EnvironmentCheckResult(ok=not messages, messages=messages)
