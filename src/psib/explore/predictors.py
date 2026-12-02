"""Lab predictors: experimental detectors with the same signature as the final pipeline.

They are handed to the final scripts (2D, compression, reconstruction, 3D) through
their ``predictor`` argument, so the final code never imports the detectors.
"""
from __future__ import annotations

from typing import Any, Mapping

from psib.explore.detection import configured_prediction


def detector_predictor(cfg: Mapping[str, Any], legacy_settings: Mapping[str, Any] | None = None):
    """Predictor for a configuration whose ``detection`` section is enabled (or any config)."""
    def predictor(hu, liver, spacing):
        return configured_prediction(hu, liver, spacing, cfg, legacy_settings)["mask"]
    return predictor


def settings_predictor(settings: Mapping[str, Any], cfg: Mapping[str, Any]):
    """Predictor for a configuration resolved from a lab run (detector or pipeline settings)."""
    # Same dispatch the 3D evaluation used before the split (legacy settings included).
    if "detection" in settings:
        active = {**cfg, "detection": {"enabled": True, **settings["detection"]}}
        return detector_predictor(active, settings)
    if "pipeline_config" in settings:
        return detector_predictor(settings["pipeline_config"], None)
    return detector_predictor(cfg, settings)
