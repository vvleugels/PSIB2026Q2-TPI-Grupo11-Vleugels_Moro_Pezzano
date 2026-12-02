"""Compatibility launcher: this script now lives in scripts/explore/analyze_agreement.py."""
import importlib
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "explore" / "analyze_agreement.py"), run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("scripts.explore.analyze_agreement")
