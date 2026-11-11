# ANNOTATED COPY of calibration/__init__.py – documentation only.
# A folder with an __init__.py is a Python "package": gui.py can then write
# "from calibration.calibration_window import CalibrationWindow".
# The two names below are what "from calibration import ..." offers.
"""Geometric calibration (checkerboard) of the cameras streamed by the app."""

from .parameter_engine import ParameterFindingEngine
from .pattern import PatternSpec

# __all__: the names exported by "from calibration import *".
__all__ = ["ParameterFindingEngine", "PatternSpec"]
