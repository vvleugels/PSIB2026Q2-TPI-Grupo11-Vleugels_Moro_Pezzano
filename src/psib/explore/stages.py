"""Step-by-step view of one slice for the lab: every intermediate image of the pipeline.

Order of the classical pipeline (the one used by the final flow):

    HU crudo → ventana → suavizado → realce → bordes → umbral → morfología → resultado

With a detector enabled (``detection.enabled``), the stages after the window are replaced
by the detector's own outputs (score map, candidates, mask).

``StageEngine`` keeps a per-stage cache: each stage is keyed on its own parameters and
on the key of the previous stage, so changing e.g. the enhancement does not recompute the
window or the smoothing. ``slice_stages`` is the one-shot functional version.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from typing import Any

import numpy as np

from psib.core.metrics import dice_score, iou_score
from psib.core.preprocessing import denoise, enhance, normalize_slice_hu
from psib.core.segmentation import _validate_settings, compute_threshold, postprocess_mask
from psib.explore.edge_analysis import edge_map, sharpen_with_laplacian

THRESHOLD_KEYS = ("method", "threshold", "k", "direction")
MORPHOLOGY_KEYS = ("opening", "closing", "fill_holes", "footprint", "radius", "min_area")
EDGE_OPERATORS = ("none", "sobel", "prewitt", "laplace")
STAGE_TITLES = {
    "hu": "Original (HU)", "window": "Ventana", "denoise": "Suavizado", "enhance": "Realce",
    "edges": "Bordes", "threshold": "Umbral", "morphology": "Morfología", "result": "Resultado",
    "detector": "Detector", "classification": "Clasificación",
}


@dataclass
class Stage:
    """One step: an image (float) and/or a mask (bool), the parameters used and extra info."""
    key: str
    title: str
    image: np.ndarray | None = None
    mask: np.ndarray | None = None
    params: dict[str, Any] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)


def _signature(previous: str, params: Any) -> str:
    return previous + "|" + json.dumps(params, sort_keys=True, default=str)


def stage_params(cfg: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Split a configuration mapping into the parameters each stage depends on."""
    pre = cfg.get("preprocessing", {})
    segmentation = _validate_settings(dict(cfg.get("segmentation", {})))
    edges = dict(cfg.get("edge_analysis", {}))
    operator = str(edges.get("operator", "none")).lower()
    if operator not in EDGE_OPERATORS:
        raise ValueError(f"edge_analysis.operator debe ser uno de {EDGE_OPERATORS}.")
    alpha = float(edges.get("sharpen_alpha", 0.5))
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("edge_analysis.sharpen_alpha debe ser finito y no negativo.")
    return {
        "window": dict(pre.get("hu_window", {})),
        "denoise": dict(pre.get("denoising", {})),
        "enhance": dict(pre.get("enhancement", {})),
        "edges": {"operator": operator, "sharpen_alpha": alpha},
        "threshold": {key: segmentation[key] for key in THRESHOLD_KEYS},
        "morphology": {key: segmentation[key] for key in MORPHOLOGY_KEYS},
    }


class StageEngine:
    """Stages of one slice with a per-stage cache.

    ``computed`` lists the stages recomputed by the last ``run`` call (handy for the GUI
    status bar and for tests).
    """

    def __init__(self, hu: np.ndarray, liver: np.ndarray, spacing=(1.0, 1.0),
                 reference: np.ndarray | None = None, context=None):
        self.hu = np.asarray(hu, dtype=np.float32)
        self.liver = np.asarray(liver, dtype=bool)
        if self.hu.ndim != 2 or self.hu.shape != self.liver.shape:
            raise ValueError("El corte y la máscara hepática deben ser 2D y de igual forma.")
        self.reference = None if reference is None else np.asarray(reference, dtype=bool)
        self.spacing = tuple(float(value) for value in spacing)
        # Neighbouring-slice context for local detectors (local_segmentation.context_from_volume).
        self.context = context
        self._cache: dict[str, tuple[str, Stage]] = {}
        self.computed: list[str] = []

    def _stage(self, key: str, signature: str, build) -> Stage:
        cached = self._cache.get(key)
        if cached is not None and cached[0] == signature:
            return cached[1]
        stage = build()
        self._cache[key] = (signature, stage)
        self.computed.append(key)
        return stage

    def run(self, cfg: Mapping[str, Any]) -> list[Stage]:
        """All stages for configuration ``cfg`` (same layout as config.yaml / lab.yaml)."""
        self.computed = []
        hu, liver = self.hu, self.liver
        stages = [self._stage("hu", "hu", lambda: Stage(
            "hu", STAGE_TITLES["hu"], image=hu,
            info={"min_hu": float(hu.min()), "max_hu": float(hu.max())}))]
        if cfg.get("detection", {}).get("enabled", False):
            return stages + self._detector_stages(cfg)
        params = stage_params(cfg)

        sig = _signature("hu", params["window"])
        window = self._stage("window", sig, lambda: Stage(
            "window", STAGE_TITLES["window"], params=params["window"],
            image=normalize_slice_hu(hu, params["window"], liver_mask=liver)))
        sig = _signature(sig, params["denoise"])
        smooth = self._stage("denoise", sig, lambda: Stage(
            "denoise", STAGE_TITLES["denoise"], params=params["denoise"],
            image=denoise(window.image, params["denoise"], liver_mask=liver)))
        sig = _signature(sig, params["enhance"])
        enhanced = self._stage("enhance", sig, lambda: Stage(
            "enhance", STAGE_TITLES["enhance"], params=params["enhance"],
            image=enhance(smooth.image, params["enhance"], liver_mask=liver)))
        sig = _signature(sig, params["edges"])
        edges = self._stage("edges", sig, lambda: self._edges(enhanced.image, params["edges"]))
        sig = _signature(sig, params["threshold"])
        threshold = self._stage("threshold", sig, lambda: self._threshold(
            edges.info["segmented_image"], cfg, params["threshold"]))
        sig = _signature(sig, params["morphology"])
        morphology = self._stage("morphology", sig, lambda: self._morphology(threshold, cfg, params["morphology"]))
        classification = cfg.get("classification", {})
        if classification.get("method", "otsu") != "otsu":
            from psib.final.pipeline import predict_slice
            sig = _signature(sig, classification)
            classified = self._stage("classification", sig, lambda: Stage(
                "classification", STAGE_TITLES["classification"], image=hu,
                mask=predict_slice(hu, liver, cfg, spacing=self.spacing), params=dict(classification)))
            result = self._stage("result", sig, lambda: self._result(classified.mask))
            return stages + [window, smooth, enhanced, edges, threshold, morphology, classified, result]
        result = self._stage("result", sig, lambda: self._result(morphology.mask))
        return stages + [window, smooth, enhanced, edges, threshold, morphology, result]

    # -- individual stages ---------------------------------------------------------------
    def _edges(self, image, params) -> Stage:
        operator = params["operator"]
        if operator == "none":
            return Stage("edges", STAGE_TITLES["edges"], image=image, params=params,
                         info={"skipped": True, "segmented_image": image})
        response = edge_map(image, operator, liver_mask=self.liver)
        # Only the Laplacian feeds back into the segmented image (Laplacian sharpening);
        # Sobel/Prewitt are shown for inspection, as in the lab 2D runner.
        segmented = (sharpen_with_laplacian(image, params["sharpen_alpha"], response=response)
                     if operator == "laplace" else image)
        return Stage("edges", STAGE_TITLES["edges"], image=response, params=params,
                     info={"skipped": False, "segmented_image": segmented,
                           "sharpened": operator == "laplace"})

    def _threshold(self, image, cfg, params) -> Stage:
        value, raw = compute_threshold(image, self.liver, cfg.get("segmentation", {}))
        return Stage("threshold", STAGE_TITLES["threshold"], image=image, mask=raw, params=params,
                     info={"threshold": value, "pixels": int(raw.sum()),
                           "empty_reason": None if value is not None else "hígado vacío o constante"})

    def _morphology(self, threshold: Stage, cfg, params) -> Stage:
        if threshold.info["threshold"] is None:
            mask = threshold.mask.copy()
        else:
            mask = postprocess_mask(threshold.mask, self.liver, cfg.get("segmentation", {}))
        return Stage("morphology", STAGE_TITLES["morphology"], image=threshold.image, mask=mask,
                     params=params, info={"pixels": int(mask.sum()),
                                          "removed": int(threshold.mask.sum()) - int((mask & threshold.mask).sum()),
                                          "added": int((mask & ~threshold.mask).sum())})

    def _result(self, mask) -> Stage:
        info: dict[str, Any] = {"pixels": int(mask.sum())}
        if self.reference is not None:
            info.update(dice=dice_score(mask, self.reference), iou=iou_score(mask, self.reference),
                        reference_pixels=int(self.reference.sum()))
        return Stage("result", STAGE_TITLES["result"], image=self.hu, mask=mask, info=info)

    def _detector_stages(self, cfg) -> list[Stage]:
        from psib.explore.detection import configured_prediction
        params = {key: cfg.get(key) for key in ("detection", "local_pipeline", "preprocessing", "segmentation")}
        sig = _signature("hu", params)
        window_cfg = dict(cfg.get("preprocessing", {}).get("hu_window", {}))
        window = self._stage("window", _signature("hu", window_cfg), lambda: Stage(
            "window", STAGE_TITLES["window"], params=window_cfg,
            image=normalize_slice_hu(self.hu, window_cfg, liver_mask=self.liver)))

        def build():
            output = configured_prediction(self.hu, self.liver, self.spacing[:2], cfg, context=self.context)
            image = next((np.asarray(output[key], dtype=np.float32) for key in ("score", "scores", "image")
                          if isinstance(output.get(key), np.ndarray) and output[key].shape == self.hu.shape), None)
            candidates = next((np.asarray(output[key], dtype=bool) for key in ("candidates", "candidate_mask")
                               if isinstance(output.get(key), np.ndarray) and output[key].shape == self.hu.shape), None)
            return Stage("detector", STAGE_TITLES["detector"], image=image, mask=candidates,
                         params=dict(cfg.get("detection", {})),
                         info={"method": cfg["detection"].get("method"), "final_mask": np.asarray(output["mask"], bool),
                               "outputs": sorted(output)})
        detector = self._stage("detector", sig, build)
        result = self._stage("result", sig, lambda: self._result(detector.info["final_mask"]))
        return [window, detector, result]


def slice_stages(hu, liver, cfg: Mapping[str, Any], spacing=(1.0, 1.0), reference=None) -> list[Stage]:
    """One-shot version of :class:`StageEngine` (no cache between calls)."""
    return StageEngine(hu, liver, spacing, reference).run(cfg)
