"""The final 2D method of the TPI, in one place.

HU window → smoothing → (optional enhancement) → threshold (Otsu, darker class)
→ opening, closing, hole filling and minimum area, all inside the liver ROI.
Every final script (2D run, compression, reconstruction, 3D) predicts through
``predict_slice`` unless the lab passes its own predictor.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping
from functools import lru_cache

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
                  settings: Mapping[str, Any] | None = None, spacing=(1.0, 1.0, 1.0)) -> np.ndarray:
    """Final prediction for one HU slice: preprocessing from ``cfg``, threshold settings
    from ``settings`` (default ``cfg['segmentation']``)."""
    image = prepare_enhanced_slice(hu, cfg, liver_mask=liver)
    baseline = segment_slice(image, liver, settings if settings is not None else cfg.get("segmentation", {}))
    classification = cfg.get("classification", {})
    method = classification.get("method", "otsu")
    if method == "otsu":
        return baseline
    if method not in ("glcm", "glcm_wavelets"):
        raise ValueError(f"Clasificación desconocida: {method}")
    path = classification.get("model_path")
    if not path:
        raise ValueError("Primero ejecutá la comparación wavelet y guardá una configuración con el modelo.")
    from psib.explore.wavelet_classifier import predict_classified
    bundle = _classification_bundle(str(path))
    if bundle["method"] != method:
        raise ValueError("El modelo guardado no corresponde al método de clasificación elegido.")
    expected = {key: cfg.get(key, {}) for key in ("preprocessing", "segmentation")}
    if bundle["baseline_config"] != expected:
        raise ValueError("El modelo fue entrenado con otra configuración de Otsu. Repetí la comparación.")
    return predict_classified(hu, liver, spacing, baseline, bundle)


@lru_cache(maxsize=8)
def _classification_bundle(path: str):
    from psib.explore.wavelet_classifier import load_model
    return load_model(path)


def make_predictor(cfg: Mapping[str, Any], settings: Mapping[str, Any] | None = None) -> Predictor:
    """Predictor bound to one configuration (signature shared with the lab's predictors)."""
    def predictor(hu, liver, spacing=(1.0, 1.0, 1.0)):
        return predict_slice(hu, liver, cfg, settings, spacing)
    return predictor
