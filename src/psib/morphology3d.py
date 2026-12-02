"""Compatibility alias: this module now lives in psib.core.morphology3d."""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("psib.core.morphology3d")
