"""install_paths.py – where the installed pieces are.

Paths in config.json ("model_environments", "tmiv") may be relative: they are read from the
project folder (PFE025, the folder holding INSTALL.md), so the same config works on every PC.
install/setup.ps1 puts everything under PFE025/external/. Absolute paths still work as before.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_FOLDER = Path(__file__).resolve().parents[2]          # PFE025/Synchronisation/shared → PFE025


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_FOLDER / path
