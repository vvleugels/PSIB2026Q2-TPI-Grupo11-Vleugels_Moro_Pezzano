"""Supervised GLCM tissue classifier that only ADDS tumour pixels to the final method.

final_mask = baseline_mask ∪ cleaned_additions   (every baseline pixel survives)

* Reference lesions are 3D, 26-connected components of the tumour label; a lesion is a
  *target* when its maximum axial Feret diameter (mm, voxel centres, image spacing) is at
  least ``MIN_DIAMETER_MM``. Smaller reference lesions are *ignored* (never "healthy") in
  training targets and in the primary scores. The diameter is never a prediction feature
  and predictions are never filtered by size.
* Features come from :mod:`psib.explore.glcm_features` and never see tumour labels.
* The model is a StandardScaler + L2 logistic regression, stored as plain JSON numbers.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage
from skimage.morphology import disk

from psib.core.morphology3d import tumor_components_3d
from psib.explore.glcm_features import FeatureConfig, local_glcm_features

DEV_IDS = (3, 9, 57, 76, 94, 99, 101, 105, 117)
MIN_DIAMETER_MM = 10.0
LESION_CONNECTIVITY = 26
FEATURE_SETS = {
    "intensity": ("hu", "local_mean_hu", "local_std_hu"),
    "energy": ("energy",),
    "intensity_glcm": ("hu", "local_mean_hu", "local_std_hu",
                       "contrast", "homogeneity", "energy", "correlation", "entropy"),
}
BUNDLE_SCHEMA = 1


# ---------------------------------------------------------------------------------------
# Reference lesions: targets (≥ 10 mm) and ignored small lesions
# ---------------------------------------------------------------------------------------
@dataclass
class LesionMasks:
    target: np.ndarray        # bool volume: voxels of eligible lesions
    ignore: np.ndarray        # bool volume: voxels of reference lesions below the cutoff
    lesions: list[dict]       # one record per 3D lesion, with "eligible"


def lesion_masks(labels: np.ndarray, spacing, min_diameter_mm: float = MIN_DIAMETER_MM) -> LesionMasks:
    """Split the tumour label (value 2) of a full volume into target and ignore masks."""
    labels = np.asarray(labels)
    tumour = labels == 2
    target = np.zeros(labels.shape, dtype=bool)
    ignore = np.zeros(labels.shape, dtype=bool)
    records, data = tumor_components_3d(np.where(tumour, 2, 0).astype(np.uint8), spacing,
                                        connectivity=LESION_CONNECTIVITY)
    if not records:
        return LesionMasks(target, ignore, [])
    component_labels, bounds, _ = data
    crop = tuple(slice(start, stop) for start, stop in bounds)
    eligible_ids = [r["component_id"] for r in records if r["max_axial_feret_mm"] >= min_diameter_mm]
    small_ids = [r["component_id"] for r in records if r["max_axial_feret_mm"] < min_diameter_mm]
    target[crop] = np.isin(component_labels, eligible_ids)
    ignore[crop] = np.isin(component_labels, small_ids)
    lesions = [{**{k: r[k] for k in ("component_id", "voxel_count", "volume_cm3", "max_axial_feret_mm",
                                     "bbox_start_z", "extent_z_mm")},
                "eligible": r["max_axial_feret_mm"] >= min_diameter_mm} for r in records]
    return LesionMasks(target, ignore, lesions)


# ---------------------------------------------------------------------------------------
# Scoped scores (identical ignore mask for baseline and hybrid)
# ---------------------------------------------------------------------------------------
def scoped_scores(prediction: np.ndarray, target: np.ndarray, ignore: np.ndarray,
                  pixel_volume: float = 1.0) -> dict[str, float]:
    """Dice / recall / false positives after removing ``ignore`` from prediction and reference.

    Dice is 1 when both scoped masks are empty and 0 for a prediction on an empty reference.
    Recall is NaN without target pixels. False positives are predicted pixels outside every
    reference tumour (ignored small lesions are not false positives, and not true positives).
    """
    prediction = np.asarray(prediction, bool) & ~np.asarray(ignore, bool)
    target = np.asarray(target, bool)
    tp = int(np.count_nonzero(prediction & target))
    predicted, reference = int(np.count_nonzero(prediction)), int(np.count_nonzero(target))
    if predicted + reference == 0:
        dice = 1.0
    else:
        dice = 2.0 * tp / (predicted + reference)
    return {"dice": dice, "recall": tp / reference if reference else float("nan"),
            "tp": tp, "predicted": predicted, "reference": reference,
            "fp": predicted - tp, "fp_volume": (predicted - tp) * pixel_volume}


# ---------------------------------------------------------------------------------------
# Additions-only fusion
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FusionConfig:
    threshold: float = 0.5            # on the classifier probability
    opening_mm: float = 0.0           # radius of an opening applied to the additions only
    min_area_mm2: float = 20.0        # additions smaller than this (per 2D component) are dropped

    def to_dict(self) -> dict:
        return {"threshold": self.threshold, "opening_mm": self.opening_mm, "min_area_mm2": self.min_area_mm2}


def clean_additions(candidates: np.ndarray, spacing, fusion: FusionConfig) -> np.ndarray:
    result = np.asarray(candidates, bool)
    if fusion.opening_mm > 0 and result.any():
        radius = max(1, int(round(fusion.opening_mm / float(np.mean(spacing[:2])))))
        result = ndimage.binary_opening(result, structure=disk(radius).astype(bool))
    if fusion.min_area_mm2 > 0 and result.any():
        labels, count = ndimage.label(result, structure=np.ones((3, 3), bool))
        areas = np.bincount(labels.ravel(), minlength=count + 1) * float(spacing[0]) * float(spacing[1])
        keep = areas >= fusion.min_area_mm2
        keep[0] = False
        result = keep[labels]
    return result


def fuse(baseline: np.ndarray, probability: np.ndarray, liver: np.ndarray, valid: np.ndarray,
         spacing, fusion: FusionConfig) -> dict[str, np.ndarray]:
    """``baseline ∪ clean(probability ≥ t ∧ liver ∧ valid)``; nothing destructive after the union."""
    baseline = np.asarray(baseline, bool)
    liver, valid = np.asarray(liver, bool), np.asarray(valid, bool)
    with np.errstate(invalid="ignore"):
        candidates = (np.nan_to_num(probability, nan=0.0) >= fusion.threshold) & liver & valid
    additions = clean_additions(candidates, spacing, fusion) & liver
    mask = baseline | additions
    assert not (baseline & ~mask).any(), "a baseline pixel was removed"
    return {"mask": mask, "additions": additions & ~baseline, "candidates": candidates}


# ---------------------------------------------------------------------------------------
# Model (plain numbers, no pickle)
# ---------------------------------------------------------------------------------------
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


def probability_map(features, model: LinearModel, liver: np.ndarray) -> np.ndarray:
    """Classifier probability for every valid liver pixel (NaN elsewhere: abstain)."""
    result = np.full(liver.shape, np.nan)
    usable = np.asarray(liver, bool) & features.valid
    if usable.any():
        X = features.matrix(model.feature_names, usable)
        finite = np.isfinite(X).all(axis=1)
        values = np.full(len(X), np.nan)
        if finite.any():
            values[finite] = model.probability(X[finite])
        result[usable] = values
    return result


# ---------------------------------------------------------------------------------------
# Training samples
# ---------------------------------------------------------------------------------------
def sample_pixels(target: np.ndarray, healthy: np.ndarray, usable: np.ndarray, spacing, rng,
                  n_tumour: int, n_healthy: int) -> tuple[np.ndarray, np.ndarray]:
    """Seeded pixel samples of one slice: half of the tumour sample from lesion borders, half
    from interiors; half of the healthy sample from a 5 mm ring around tumour, half anywhere
    in healthy liver. Ignored pixels are neither (they are excluded from ``healthy`` and
    ``target`` by the caller). Returns (indices into the flattened slice, labels)."""
    target, healthy = target & usable, healthy & usable
    ring_px = max(1, int(round(5.0 / float(np.mean(spacing[:2])))))
    border = target & ~ndimage.binary_erosion(target)
    near = healthy & ndimage.binary_dilation(target, iterations=ring_px) if target.any() else healthy & False

    def take(mask, n):
        index = np.flatnonzero(mask.ravel())
        if n <= 0 or index.size == 0:
            return np.zeros(0, dtype=np.int64)
        return rng.choice(index, size=min(n, index.size), replace=False)

    tumour = np.concatenate([take(border, n_tumour // 2), take(target & ~border, n_tumour - n_tumour // 2)])
    normal = np.concatenate([take(near, n_healthy // 2), take(healthy, n_healthy - n_healthy // 2)])
    normal = np.unique(normal)
    tumour = np.unique(tumour)
    index = np.concatenate([tumour, normal])
    return index, np.concatenate([np.ones(tumour.size, int), np.zeros(normal.size, int)])


# ---------------------------------------------------------------------------------------
# Bundle: everything needed to reproduce predictions
# ---------------------------------------------------------------------------------------
def bundle_hash(bundle: Mapping) -> str:
    payload = json.dumps({k: v for k, v in bundle.items() if k != "sha256"}, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def save_bundle(path: Path, bundle: dict) -> Path:
    bundle = {**bundle, "schema": BUNDLE_SCHEMA}
    bundle["sha256"] = bundle_hash(bundle)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return path


def load_bundle(path: Path) -> dict:
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    if bundle.get("schema") != BUNDLE_SCHEMA:
        raise ValueError(f"Bundle con esquema {bundle.get('schema')!r}; se esperaba {BUNDLE_SCHEMA}.")
    if bundle.get("sha256") != bundle_hash(bundle):
        raise ValueError("El bundle fue modificado después de congelarse (hash distinto).")
    return bundle


def predict_hybrid(hu: np.ndarray, liver: np.ndarray, spacing, bundle: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Baseline (final method) plus classifier additions for one slice."""
    from psib.final.pipeline import predict_slice
    liver = np.asarray(liver, bool)
    baseline = predict_slice(hu, liver, bundle["baseline_config"])
    features = local_glcm_features(hu, liver, spacing, FeatureConfig.from_dict(bundle["feature_config"]))
    model = LinearModel.from_dict(bundle["model"])
    probability = probability_map(features, model, liver)
    fused = fuse(baseline, probability, liver, features.valid, spacing, FusionConfig(**bundle["fusion"]))
    return {"baseline": baseline, "probability": probability, "valid": features.valid, **fused}


def bundle_predictor(bundle_path) -> Any:
    """``predictor(hu, liver, spacing) -> mask`` for the final scripts' injected-predictor hooks."""
    bundle = load_bundle(Path(bundle_path))

    def predictor(hu, liver, spacing):
        return predict_hybrid(hu, liver, spacing, bundle)["mask"]
    return predictor
