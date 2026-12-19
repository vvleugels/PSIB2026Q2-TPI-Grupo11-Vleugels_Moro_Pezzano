"""Component classification with optional local Haar features."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from psib.explore import glcm_classifier as gc
from psib.explore.glcm_features import FeatureConfig, local_glcm_features
from psib.explore.wavelet_features import WAVELET_NAMES, haar_features

BASE_NAMES = tuple(n for n in gc.COMPONENT_FEATURES if n != "support_3d")
METHODS = ("otsu", "glcm", "glcm_wavelets")


def component_data(hu, liver, spacing, baseline, config=None, *, include_haar=True):
    """Compute both feature sets on the same components, without reference tumour labels."""
    config = config or FeatureConfig(window_mm=11.0)
    labels, count = gc.baseline_components(baseline)
    if not count:
        return labels, np.empty((0, len(BASE_NAMES) + (len(WAVELET_NAMES) if include_haar else 0)))
    maps = local_glcm_features(hu, liver, spacing, config).features
    base = gc.component_features(labels, count, maps, spacing)
    base = base[:, [gc.COMPONENT_FEATURES.index(n) for n in BASE_NAMES]]
    if not include_haar:
        return labels, base
    wave = haar_features(hu, liver, spacing, config)
    index = np.arange(1, count + 1)
    extra = np.column_stack([ndimage.mean(np.nan_to_num(wave[n]), labels, index) for n in WAVELET_NAMES])
    return labels, np.column_stack((base, extra))


def fit_model(X, y, method):
    names = BASE_NAMES + (WAVELET_NAMES if method == "glcm_wavelets" else ())
    X = np.asarray(X, float)[:, :len(names)]
    if len(np.unique(y)) < 2:
        raise ValueError("Se necesitan componentes de tumor y de tejido sano para entrenar.")
    fill = np.array([np.mean(c[np.isfinite(c)]) if np.isfinite(c).any() else 0.0 for c in X.T])
    model = gc.LinearModel.fit(np.where(np.isfinite(X), X, fill), y, names)
    return {"model": model.to_dict(), "fill": fill.tolist(), "threshold": 0.5, "method": method}


def apply_model(labels, X, bundle):
    model = gc.LinearModel.from_dict(bundle["model"])
    X = X[:, :len(model.feature_names)]
    if not len(X):
        return np.zeros(labels.shape, bool)
    probability = model.probability(np.where(np.isfinite(X), X, np.asarray(bundle["fill"])))
    keep = np.r_[False, probability >= float(bundle["threshold"])]
    return keep[labels]


def load_model(path):
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    if bundle.get("schema") != 1 or bundle.get("method") not in METHODS[1:]:
        raise ValueError("Modelo de características inválido.")
    return bundle


def predict_classified(hu, liver, spacing, baseline, bundle):
    labels, X = component_data(hu, liver, spacing, baseline, FeatureConfig.from_dict(bundle["feature_config"]),
                               include_haar=bundle["method"] == "glcm_wavelets")
    return apply_model(labels, X, bundle)
