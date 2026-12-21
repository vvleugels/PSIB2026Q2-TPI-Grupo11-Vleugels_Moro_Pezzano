"""Compare Otsu and component classifiers with and without wavelets, holding patients out."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from psib.core.config import load_config
from psib.core.data_io import load_segmentation, iter_case_slices
from psib.explore import glcm_classifier as gc
from psib.explore.glcm_features import FeatureConfig
from psib.explore.wavelet_classifier import component_data, fit_model, apply_model
from psib.final.pipeline import predict_slice
from scripts.explore.glcm_classifier import select_target_slices, CONTROL_SLICES, SEED


def compare(config_path, output, *, quick=False):
    cfg = load_config(config_path)
    cfg.pop("classification", None)  # Always compare against the unclassified Otsu baseline.
    if cfg.get("detection", {}).get("enabled") or cfg.get("segmentation", {}).get("method") != "otsu":
        raise ValueError("Elegí Otsu sin detector experimental antes de comparar.")
    data = Path(cfg["data_dir"])
    from psib.core.data_io import list_cases
    from psib.explore.glcm_classifier import dev_ids
    ids = list(dev_ids(data))
    available = set(list_cases(data))
    if len(ids) < 2 or not set(ids) <= available:
        raise ValueError("Se necesitan al menos dos pacientes de desarrollo disponibles.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    feature_cfg = FeatureConfig(window_mm=11.0)
    patients = {}
    for case in ids:
        labels = load_segmentation(case, data)
        # Obtain physical spacing without loading CT twice.
        from psib.core.data_io import case_geometry
        _, spacing = case_geometry(case, data)
        masks = gc.lesion_masks(labels, spacing)
        if quick:
            # Keep a spread of axial positions for a fast preliminary comparison.
            target_z = np.flatnonzero(masks.target.any(axis=(0, 1)))
            picks = target_z[np.linspace(0, len(target_z) - 1, min(5, len(target_z))).round().astype(int)].tolist() \
                if len(target_z) else []
        else:
            picks = select_target_slices(masks.target)
        controls = np.flatnonzero((labels > 0).any(axis=(0, 1)) & ~masks.target.any(axis=(0, 1)))
        rng = np.random.default_rng(SEED + case)
        if len(controls):
            n_controls = 3 if quick else CONTROL_SLICES
            picks = sorted(set(picks) | set(rng.choice(controls, min(n_controls, len(controls)), replace=False)))
        items = []
        print(f"Caso {case:03d}: procesando {len(picks)} cortes", flush=True)
        for i, (z, hu, seg, spacing) in enumerate(iter_case_slices(case, picks, data), 1):
            liver = seg > 0
            base = predict_slice(hu, liver, cfg)
            components, X = component_data(hu, liver, spacing, base, feature_cfg)
            target, ignore = masks.target[:, :, z], masks.ignore[:, :, z]
            y = gc.component_labels(components, len(X), target, ignore)
            # Store counts per component, not full images, for patient-level evaluation.
            labels_flat = components.ravel()
            n = len(X) + 1
            sizes = np.bincount(labels_flat, weights=(~ignore).ravel(), minlength=n)[1:]
            hits = np.bincount(labels_flat, weights=target.ravel(), minlength=n)[1:]
            items.append((X, y, sizes, hits, int(target.sum())))
            print(f"  Corte {i}/{len(picks)} listo", flush=True)
        patients[case] = items
        print(f"Características del caso {case:03d} listas", flush=True)
    rows = []
    def train(cases, method):
        items = [item for c in cases for item in patients[c]]
        X = np.vstack([i[0] for i in items]); y = np.concatenate([i[1] for i in items])
        keep = y >= 0
        return fit_model(X[keep], y[keep], method)
    for case in ids:
        train_ids = [c for c in ids if c != case]
        models = {m: train(train_ids, m) for m in ("glcm", "glcm_wavelets")}
        for method in ("otsu", "glcm", "glcm_wavelets"):
            tp = pred = ref = 0
            for X, _, sizes, hits, reference in patients[case]:
                keep = np.ones(len(X), dtype=bool)
                if method != "otsu" and len(X):
                    bundle = models[method]
                    model = gc.LinearModel.from_dict(bundle["model"])
                    features = X[:, :len(model.feature_names)]
                    features = np.where(np.isfinite(features), features, np.asarray(bundle["fill"]))
                    keep = model.probability(features) >= bundle["threshold"]
                tp += int(hits[keep].sum()); pred += int(sizes[keep].sum()); ref += reference
            rows.append(dict(case_id=case, method=method, dice=2 * tp / (pred + ref) if pred + ref else 1.,
                             tp=tp, predicted=pred, reference=ref))
        print(f"Evaluado caso {case:03d}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "per_case.csv", index=False)
    frame.groupby("method", sort=False).dice.agg(["mean", "std", "count"]).to_csv(output / "summary.csv")
    # Refit for later inference. These bundles are not used for the held-out scores above.
    for method in ("glcm", "glcm_wavelets"):
        bundle = {"schema": 1, "method": method, "feature_config": feature_cfg.to_dict(), "quick": quick,
                  "baseline_config": {k: cfg[k] for k in ("preprocessing", "segmentation")},
                  "development_ids": ids, **train(ids, method)}
        (output / f"{method}.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(frame.groupby("method", sort=False).dice.mean().to_string(), flush=True)
    print(f"Resultados: {output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quick", action="store_true", help="Comparación preliminar con hasta 8 cortes por paciente")
    args = parser.parse_args()
    cfg = load_config(args.config)
    output = args.output or Path(cfg["_output_dir"]) / "wavelet_comparison" / datetime.now().strftime("%Y%m%d-%H%M%S")
    compare(args.config, output, quick=args.quick)


if __name__ == "__main__":
    main()
