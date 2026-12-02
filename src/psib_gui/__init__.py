"""Desktop GUI of the TPI (Tkinter), with two separate modes.

- ``final_mode``: the chosen method with its 2D and 3D evaluation (read-only method).
- ``lab_mode``: step-by-step view of a slice, every filter/threshold/detector, A/B comparison
  and launchers for every exploratory script.

``forms``, ``render``, ``results`` and ``tasks`` hold the display-independent logic (tested
without Tk); ``widgets`` and ``viewer`` are shared Tk pieces; ``app`` builds the window.
Start it with ``python scripts/gui.py`` (or PSIB.bat / liver_tumor.sh).
"""
