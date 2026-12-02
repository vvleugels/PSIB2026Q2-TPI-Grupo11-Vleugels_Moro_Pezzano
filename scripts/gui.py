"""Launch the desktop GUI of the TPI (the code lives in src/psib_gui/).

    python scripts/gui.py

Two modes: «Flujo final» (chosen method, 2D and 3D evaluation) and «Laboratorio»
(step-by-step stages of a slice, filters, detectors and exploratory tools).
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from psib_gui.app import App, main  # noqa: E402,F401

if __name__ == "__main__":
    main()
