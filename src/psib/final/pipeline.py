"""The final 2D method of the TPI, in one place.

HU window → smoothing → (optional enhancement) → threshold (Otsu, darker class)
→ opening, closing, hole filling and minimum area, all inside the liver ROI.
Every final script (2D run, compression, reconstruction, 3D) predicts through
``predict_slice`` unless the lab passes its own predictor.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np

from psib.core.preprocessing import prepare_enhanced_slice
from psib.core.segmentation import segment_slice

# A predictor maps (hu_slice, liver_mask, spacing_mm) to a boolean tumor mask.
Predictor = Callable[[np.ndarray, np.ndarray, tuple], np.ndarray]


class ExperimentalConfigError(ValueError):
    """Raised when a configuration enables an experimental detector in the final flow."""


def ensure_final_config(cfg: Mapping[str, Any]) -> None:
    """Reject configurations that turn on lab-only detectors."""
    if cfg.get("detection", {}).get("enabled", False):
        raise ExperimentalConfigError(
            "Esta configuración activa un detector experimental "
            f"({cfg['detection'].get('method', '?')}). El flujo final usa solo el umbral elegido; "
            "los detectores se ejecutan desde el laboratorio: scripts/explore/run_segmentation_lab.py "
            "o scripts/explore/run_with_detector.py.")


def predict_slice(hu: np.ndarray, liver: np.ndarray, cfg: Mapping[str, Any],
                  settings: Mapping[str, Any] | None = None) -> np.ndarray:
    """Final prediction for one HU slice: preprocessing from ``cfg``, threshold settings
    from ``settings`` (default ``cfg['segmentation']``)."""
    image = prepare_enhanced_slice(hu, cfg, liver_mask=liver)
    return segment_slice(image, liver, settings if settings is not None else cfg.get("segmentation", {}))


def make_predictor(cfg: Mapping[str, Any], settings: Mapping[str, Any] | None = None) -> Predictor:
    """Predictor bound to one configuration (signature shared with the lab's predictors)."""
    def predictor(hu, liver, _spacing=None):
        return predict_slice(hu, liver, cfg, settings)
    return predictor
