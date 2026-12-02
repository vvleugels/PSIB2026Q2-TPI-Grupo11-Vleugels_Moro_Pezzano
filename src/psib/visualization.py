"""Compatibility alias: this module now lives in psib.explore.visualization."""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("psib.explore.visualization")
