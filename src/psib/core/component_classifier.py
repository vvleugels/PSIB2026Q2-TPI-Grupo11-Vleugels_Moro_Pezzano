"""Keep or reject each component of the Otsu mask, with GLCM and optional Haar wavelet features.

It lives in ``core`` because the final flow applies a trained model; training and the
leave-one-patient-out comparison stay in ``scripts/explore/compare_wavelets.py``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage

from psib.core.glcm_features import FeatureConfig, local_glcm_features
from psib.core.segmentation import _DEFAULTS as SEGMENTATION_DEFAULTS
from psib.core.wavelet_features import WAVELET_NAMES, haar_features

# Features of one baseline component (refine variant: keep or reject it).
COMPONENT_FEATURES = ("log_area_mm2", "mean_hu", "std_hu", "mean_hu_rel", "mean_border_mm", "border_fraction",
                      "eccentricity", "solidity", "contrast", "homogeneity", "energy", "correlation", "entropy",
                      "support_3d")

BASE_NAMES = tuple(n for n in COMPONENT_FEATURES if n != "support_3d")
METHODS = ("otsu", "glcm", "glcm_wavelets")


def baseline_components(baseline: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected components of a 2D baseline mask (same connectivity as the final method)."""
    return ndimage.label(np.asarray(baseline, bool), structure=np.ones((3, 3), bool))


def component_features(labels: np.ndarray, count: int, maps: Mapping[str, np.ndarray], spacing,
                       neighbours: Sequence[np.ndarray | None] = ()) -> np.ndarray:
    """One row per component (``COMPONENT_FEATURES`` order). ``maps`` are the full-size feature
    maps of :func:`local_glcm_features`; ``neighbours`` are the baseline masks of slices z−1/z+1
    (``None`` when that slice does not exist). No tumour label is used."""
    from skimage.measure import regionprops
    rows = np.full((count, len(COMPONENT_FEATURES)), np.nan)
    if count == 0:
        return rows
    pixel_area = float(spacing[0]) * float(spacing[1])
    edge_mm = 1.5 * float(np.mean(spacing[:2]))
    index = np.arange(1, count + 1)

    def mean_of(name):
        values = np.nan_to_num(maps[name], nan=0.0)
        finite = np.isfinite(maps[name])
        totals = ndimage.sum(values, labels, index)
        counts = ndimage.sum(finite, labels, index)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.asarray(totals) / np.asarray(counts)

    areas = np.asarray(ndimage.sum(np.ones_like(labels), labels, index)) * pixel_area
    hu_mean = mean_of("hu")
    hu_sq = np.asarray(ndimage.sum(np.nan_to_num(maps["hu"]) ** 2, labels, index)) / np.maximum(areas / pixel_area, 1)
    border = np.nan_to_num(maps["border_mm"], nan=0.0)
    columns = {
        "log_area_mm2": np.log10(np.maximum(areas, 1e-6)),
        "mean_hu": hu_mean,
        "std_hu": np.sqrt(np.maximum(hu_sq - hu_mean ** 2, 0.0)),
        "mean_hu_rel": mean_of("hu_rel"),
        "mean_border_mm": mean_of("border_mm"),
        "border_fraction": np.asarray(ndimage.mean((labels > 0) & (border <= edge_mm), labels, index)),
    }
    for name in ("contrast", "homogeneity", "energy", "correlation", "entropy"):
        columns[name] = mean_of(name)
    shapes = {region.label: region for region in regionprops(labels)}
    columns["eccentricity"] = np.array([shapes[i].eccentricity for i in index])
    columns["solidity"] = np.array([shapes[i].solidity for i in index])
    available = [n for n in neighbours if n is not None]
    if available:
        overlap = np.mean([np.asarray(ndimage.mean(np.asarray(n, bool), labels, index)) for n in available], axis=0)
    else:
        overlap = np.zeros(count)
    columns["support_3d"] = overlap
    for j, name in enumerate(COMPONENT_FEATURES):
        rows[:, j] = columns[name]
    return rows


@dataclass
class LinearModel:
    feature_names: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, feature_names: Sequence[str], C: float = 1.0,
            sample_weight: np.ndarray | None = None) -> "LinearModel":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler().fit(X)
        classifier = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
        classifier.fit(scaler.transform(X), y, sample_weight=sample_weight)
        return cls(tuple(feature_names), scaler.mean_.copy(), scaler.scale_.copy(),
                   classifier.coef_[0].copy(), float(classifier.intercept_[0]))

    def probability(self, X: np.ndarray) -> np.ndarray:
        z = ((np.asarray(X, float) - self.mean) / self.scale) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))

    def to_dict(self) -> dict:
        return {"feature_names": list(self.feature_names), "mean": self.mean.tolist(),
                "scale": self.scale.tolist(), "coef": self.coef.tolist(), "intercept": self.intercept}

    @classmethod
    def from_dict(cls, data: Mapping) -> "LinearModel":
        return cls(tuple(data["feature_names"]), np.asarray(data["mean"], float), np.asarray(data["scale"], float),
                   np.asarray(data["coef"], float), float(data["intercept"]))


def effective_baseline(cfg: Mapping[str, Any]) -> dict[str, dict]:
    """Preprocessing and segmentation settings that change the Otsu mask, with defaults filled in.

    A saved lab configuration also lists parameters of methods that are switched off (CLAHE
    limits, the fixed threshold, k). Those must not make a trained model look incompatible.
    """
    pre, seg = cfg.get("preprocessing", {}), {**SEGMENTATION_DEFAULTS, **cfg.get("segmentation", {})}
    window, noise, enhancement = (dict(pre.get(k, {})) for k in ("hu_window", "denoising", "enhancement"))
    result = {"hu_window": {"enabled": bool(window.get("enabled", True))}}
    if result["hu_window"]["enabled"]:
        result["hu_window"].update(center=float(window.get("center", 60)), width=float(window.get("width", 400)))
    used = {"none": {}, "gaussian": {"gaussian_sigma": 0.6}, "mean": {"mean_size": 3}, "median": {"median_size": 3},
            "bilateral": {"bilateral_sigma_color": 0.08, "bilateral_sigma_spatial": 3.0}}
    method = str(noise.get("method", "gaussian")).lower()
    result["denoising"] = {"method": method, **{k: float(noise.get(k, v)) for k, v in used.get(method, {}).items()}}
    method = str(enhancement.get("method", "clahe")).lower()
    result["enhancement"] = {"method": method, "contrast": float(enhancement.get("contrast", 1.0))}
    if method == "clahe":
        result["enhancement"].update(clip_limit=float(enhancement.get("clahe_clip_limit", 0.01)),
                                     kernel_size=int(enhancement.get("clahe_kernel_size", 8)))
    unused = {"global": ("k",), "otsu": ("k", "threshold"), "statistical": ("threshold",)}[seg["method"]]
    result["segmentation"] = {k: v for k, v in seg.items() if k not in unused}
    return result


def component_data(hu, liver, spacing, baseline, config=None, *, include_haar=True):
    """Compute both feature sets on the same components, without reference tumour labels."""
    config = config or FeatureConfig(window_mm=11.0)
    labels, count = baseline_components(baseline)
    if not count:
        return labels, np.empty((0, len(BASE_NAMES) + (len(WAVELET_NAMES) if include_haar else 0)))
    maps = local_glcm_features(hu, liver, spacing, config).features
    base = component_features(labels, count, maps, spacing)
    base = base[:, [COMPONENT_FEATURES.index(n) for n in BASE_NAMES]]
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
    model = LinearModel.fit(np.where(np.isfinite(X), X, fill), y, names)
    return {"model": model.to_dict(), "fill": fill.tolist(), "threshold": 0.5, "method": method}


def apply_model(labels, X, bundle):
    model = LinearModel.from_dict(bundle["model"])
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
