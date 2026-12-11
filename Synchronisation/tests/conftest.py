"""Make the app modules importable the way main.py does (Synchronisation/ on sys.path)."""
import sys
from pathlib import Path

APP_FOLDER = Path(__file__).resolve().parent.parent
if str(APP_FOLDER) not in sys.path:
    sys.path.insert(0, str(APP_FOLDER))
