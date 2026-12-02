"""Compatibility alias: this module now lives in psib.core.features."""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("psib.core.features")
