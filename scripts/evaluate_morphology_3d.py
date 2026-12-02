"""Compatibility launcher: this script now lives in scripts/final/evaluate_morphology_3d.py."""
import importlib
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "final" / "evaluate_morphology_3d.py"), run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("scripts.final.evaluate_morphology_3d")
