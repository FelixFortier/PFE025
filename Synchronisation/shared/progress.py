"""progress.py – how a long step reports progress (implemented by the Qt step runner and by tests)."""
from typing import Protocol


class ProgressReporter(Protocol):
    def __call__(self, pct: int, msg: str) -> None: ...   # 0..100 and a short status text
    def log(self, line: str) -> None: ...                 # one raw output line (e.g. from ExternalToolRunner)
