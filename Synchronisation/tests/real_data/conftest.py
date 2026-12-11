"""TEMPORARY real-data tests (docs/test_plan_phase3_4.md §5): deleted after the lab check.

Skipped unless PFE_REAL_DATA=1 and real_data_paths.json (gitignored, next to this file) names
existing folders: {"recording": ".../recordings/record_...", "session": ".../pose_calibration_sessions/..."}.
Run:  $env:PFE_REAL_DATA=1; ..\\.venv\\Scripts\\python.exe -m pytest -q tests/real_data  (copy real_data_paths.example.json first)
"""
import json
import os
from pathlib import Path

import pytest

PATHS_FILE = Path(__file__).with_name("real_data_paths.json")


def pytest_collection_modifyitems(config, items):
    reason = None
    if os.environ.get("PFE_REAL_DATA") != "1":
        reason = "real-data tests are off (set PFE_REAL_DATA=1)"
    elif not PATHS_FILE.is_file():
        reason = f"no {PATHS_FILE.name}"
    else:
        paths = json.loads(PATHS_FILE.read_text(encoding="utf-8"))
        missing = [k for k, v in paths.items() if not Path(v).exists()]
        if missing:
            reason = f"missing folders: {', '.join(missing)}"
    if reason:
        for item in items:
            if Path(str(item.fspath)).parent == PATHS_FILE.parent:
                item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture(scope="session")
def real_paths() -> dict[str, Path]:
    return {k: Path(v) for k, v in json.loads(PATHS_FILE.read_text(encoding="utf-8")).items()}
