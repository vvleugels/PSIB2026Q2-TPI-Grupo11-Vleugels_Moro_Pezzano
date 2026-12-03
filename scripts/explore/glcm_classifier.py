"""GLCM tissue classifier (lab): manifest → audit → develop → freeze → local-volumes → test.

Development uses the nine patients of ``data/Selected_database`` with leave-one-patient-out
folds. See «GLCM tissue classification.md» and ``psib.explore.glcm_classifier``.

    python scripts/explore/glcm_classifier.py manifest --run-id dev1
    python scripts/explore/glcm_classifier.py audit    --run-id dev1
    python scripts/explore/glcm_classifier.py develop  --run-id dev1 --workers 4
"""
from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
import pandas as pd

from psib.core.config import load_config
from psib.core.data_io import case_geometry, iter_case_slices, list_cases, load_segmentation
from psib.core.preprocessing import prepare_enhanced_slice
from psib.core.segmentation import _CONNECTIVITY, _validate_settings, compute_threshold
from psib.explore import glcm_classifier as gc
from psib.explore.glcm_features import FEATURE_NAMES, FeatureConfig, local_glcm_features

DEV_DATA = ROOT / "data" / "Selected_database"
OUTPUT = ROOT / "results" / "glcm_classifier"
SEED = 2026
TARGET_SLICES = 20        # per patient: evenly spaced over the eligible-lesion z-range, end slices kept
CONTROL_SLICES = 8        # per patient: seeded liver slices without an eligible lesion
SAMPLES_PER_SLICE = 300   # tumour and healthy pixels sampled per pilot slice (per class)


def baseline_config() -> dict:
    cfg = load_config(ROOT / "config.yaml")
    return {"preprocessing": cfg["preprocessing"], "segmentation": cfg["segmentation"]}


def run_dir(run_id: str) -> Path:
    return OUTPUT / run_id


def versions() -> dict:
    import scipy
    import skimage
    import sklearn
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit-image": skimage.__version__, "scikit-learn": sklearn.__version__, "pandas": pd.__version__}


# ---------------------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------------------
def build_manifest(run_id: str, data_dir: Path) -> Path:
    out = run_dir(run_id)
    out.mkdir(parents=True, exist_ok=True)
    available = set(list_cases(data_dir))
    missing = [case for case in gc.DEV_IDS if case not in available]
    if missing:
        raise FileNotFoundError(f"Faltan pacientes de desarrollo en {data_dir}: {missing}")
    rng = np.random.default_rng(SEED)
    patients, lesion_rows = [], []
    for case in gc.DEV_IDS:
        labels = load_segmentation(case, data_dir)
        shape, spacing = case_geometry(case, data_dir)
        values = sorted(int(v) for v in np.unique(labels))
        if not set(values) <= {0, 1, 2}:
            raise ValueError(f"Caso {case}: etiquetas inesperadas {values}")
        masks = gc.lesion_masks(labels, spacing)
        liver_z = np.flatnonzero((labels > 0).any(axis=(0, 1)))
        target_z = np.flatnonzero(masks.target.any(axis=(0, 1)))
        if target_z.size:
            picks = np.unique(np.round(np.linspace(target_z[0], target_z[-1], TARGET_SLICES)).astype(int))
            picks = [int(z) for z in picks if masks.target[:, :, z].any()]
            picks = sorted(set(picks) | {int(target_z[0]), int(target_z[-1])})   # narrow end slices stay
        else:
            picks = []
        controls = [int(z) for z in liver_z if not masks.target[:, :, z].any()]
        controls = sorted(int(z) for z in rng.choice(controls, size=min(CONTROL_SLICES, len(controls)), replace=False)) \
            if controls else []
        for lesion in masks.lesions:
            lesion_rows.append({"case_id": case, **lesion})
        patients.append({"case_id": case, "shape": list(shape), "spacing": [float(s) for s in spacing],
                         "labels": values, "eligible_lesions": sum(l["eligible"] for l in masks.lesions),
                         "small_lesions": sum(not l["eligible"] for l in masks.lesions),
                         "target_slices": picks, "control_slices": controls})
        print(f"Caso {case:03d}: {patients[-1]['eligible_lesions']} lesiones >=10 mm, "
              f"{patients[-1]['small_lesions']} chicas, {len(picks)}+{len(controls)} cortes piloto", flush=True)
    folds = [{"fold": i, "test": [case], "train": [c for c in gc.DEV_IDS if c != case]}
             for i, case in enumerate(gc.DEV_IDS)]
    for fold in folds:
        train = [p for p in patients if p["case_id"] in fold["train"]]
        fold["train_eligible_lesions"] = sum(p["eligible_lesions"] for p in train)
        fold["train_patients_with_targets"] = sum(p["eligible_lesions"] > 0 for p in train)
    manifest = {"created": datetime.now(timezone.utc).isoformat(), "data_dir": str(data_dir),
                "dev_ids": list(gc.DEV_IDS), "min_diameter_mm": gc.MIN_DIAMETER_MM,
                "lesion_connectivity": gc.LESION_CONNECTIVITY, "diameter": "max axial Feret, voxel centres, mm",
                "seed": SEED, "patients": patients, "folds": folds,
                "baseline_config": baseline_config(), "versions": versions()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pd.DataFrame(lesion_rows).to_csv(out / "lesions.csv", index=False)
    print(f"Manifiesto: {out / 'manifest.json'}")
    return out


def load_manifest(run_id: str) -> dict:
    path = run_dir(run_id) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"No existe {path}: corré primero «manifest».")
    return json.loads(path.read_text(encoding="utf-8"))


def pilot_slices(patient: dict) -> list[int]:
    return sorted(set(patient["target_slices"]) | set(patient["control_slices"]))


def iter_pilot(patient: dict, data_dir: Path):
    """(z, hu, labels, spacing, target2d, ignore2d) for the pilot slices of one patient."""
    case = patient["case_id"]
    labels3d = load_segmentation(case, data_dir)
    masks = gc.lesion_masks(labels3d, patient["spacing"])
    for z, hu, labels, spacing in iter_case_slices(case, pilot_slices(patient), data_dir):
        yield z, hu, labels, spacing, masks.target[:, :, z], masks.ignore[:, :, z]


# ---------------------------------------------------------------------------------------
# audit: where does the baseline lose target pixels?
# ---------------------------------------------------------------------------------------
def stage_masks(hu, liver, cfg) -> dict[str, np.ndarray]:
    """Baseline stages: threshold, then opening, closing, hole filling and min-area, cumulatively."""
    from scipy import ndimage
    from skimage.morphology import disk
    settings = _validate_settings(cfg["segmentation"])
    image = prepare_enhanced_slice(hu, cfg, liver_mask=liver)
    _, mask = compute_threshold(image, liver, settings)
    stages = {"threshold": mask.copy()}
    footprint = disk(int(settings["radius"])).astype(bool)
    if settings["opening"]:
        mask = ndimage.binary_opening(mask, structure=footprint) & liver
        stages["opening"] = mask.copy()
    if settings["closing"]:
        mask = ndimage.binary_closing(mask, structure=footprint) & liver
        stages["closing"] = mask.copy()
    if settings["fill_holes"]:
        mask = ndimage.binary_fill_holes(mask, structure=_CONNECTIVITY) & liver
        stages["fill_holes"] = mask.copy()
    if settings["min_area"] > 0:
        labels, _ = ndimage.label(mask, structure=_CONNECTIVITY)
        keep = np.bincount(labels.ravel()) >= settings["min_area"]
        keep[0] = False
        mask = keep[labels]
        stages["min_area"] = mask.copy()
    return stages


def audit(run_id: str) -> Path:
    from psib.final.pipeline import predict_slice
    manifest = load_manifest(run_id)
    data_dir, cfg = Path(manifest["data_dir"]), manifest["baseline_config"]
    rows = []
    for patient in manifest["patients"]:
        for z, hu, labels, spacing, target, ignore in iter_pilot(patient, data_dir):
            liver = labels > 0
            stages = stage_masks(hu, liver, cfg)
            final = predict_slice(hu, liver, cfg)
            assert np.array_equal(list(stages.values())[-1], final), "audit stages differ from the final method"
            for stage, mask in stages.items():
                score = gc.scoped_scores(mask, target, ignore)
                rows.append({"case_id": patient["case_id"], "slice_index": z, "stage": stage,
                             "target_pixels": score["reference"], "covered_pixels": score["tp"],
                             "predicted_pixels": score["predicted"], "fp_pixels": score["fp"]})
        print(f"Auditado caso {patient['case_id']:03d}", flush=True)
    frame = pd.DataFrame(rows)
    out = run_dir(run_id)
    frame.to_csv(out / "audit_per_slice.csv", index=False)
    order = list(dict.fromkeys(frame.stage))
    summary = (frame.groupby(["case_id", "stage"], sort=False)[["target_pixels", "covered_pixels", "fp_pixels"]]
               .sum().reset_index())
    summary["coverage"] = summary.covered_pixels / summary.target_pixels.where(summary.target_pixels > 0)
    pivot = summary.pivot(index="case_id", columns="stage", values="coverage")[order]
    total = frame.groupby("stage", sort=False)[["target_pixels", "covered_pixels"]].sum()
    pivot.loc["total"] = (total.covered_pixels / total.target_pixels)[order]
    pivot.to_csv(out / "audit_coverage.csv")
    print("\nCobertura de tumores >=10 mm por etapa (cortes piloto):")
    print(pivot.round(3).to_string())
    return out


# ---------------------------------------------------------------------------------------
# develop: cached features, leave-one-patient-out comparison
# ---------------------------------------------------------------------------------------
WINDOWS_MM = (7.0, 11.0, 15.0)
C_VALUES = (0.1, 1.0)
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)
CLEANUPS = ((0.0, 20.0), (0.0, 50.0), (1.0, 20.0), (1.0, 50.0))   # (opening_mm, min_area_mm2)


def _cache_path(run_id: str, window_mm: float, case: int) -> Path:
    return run_dir(run_id) / "cache" / f"window_{window_mm:g}mm" / f"case_{case:03d}.npz"


def extract_patient(run_id: str, patient: dict, data_dir: str, window_mm: float, cfg: dict) -> str:
    """Features of every liver pixel of the pilot slices (+ labels, baseline) → one npz."""
    from psib.final.pipeline import predict_slice
    path = _cache_path(run_id, window_mm, patient["case_id"])
    if path.is_file():
        return str(path)
    config = FeatureConfig(window_mm=window_mm)
    parts = {key: [] for key in ("features", "slice", "row", "col", "target", "ignore", "baseline", "valid")}
    shapes = {}
    for z, hu, labels, spacing, target, ignore in iter_pilot(patient, Path(data_dir)):
        liver = labels > 0
        if not liver.any():
            continue
        result = local_glcm_features(hu, liver, spacing, config)
        baseline = predict_slice(hu, liver, cfg)
        rows, cols = np.nonzero(liver)
        parts["features"].append(np.column_stack([result.features[n][liver] for n in FEATURE_NAMES]).astype(np.float32))
        parts["slice"].append(np.full(rows.size, z, np.int32))
        parts["row"].append(rows.astype(np.int32))
        parts["col"].append(cols.astype(np.int32))
        for key, values in (("target", target), ("ignore", ignore), ("baseline", baseline), ("valid", result.valid)):
            parts[key].append(values[liver])
        shapes[z] = liver.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{key: np.concatenate(value) for key, value in parts.items()},
                        names=np.array(FEATURE_NAMES), spacing=np.array(patient["spacing"]),
                        shape=np.array(next(iter(shapes.values()))), feature_config=json.dumps(config.to_dict()))
    return str(path)


def load_cache(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def training_rows(cache: dict, names, rng) -> tuple[np.ndarray, np.ndarray]:
    """Per pilot slice: bounded seeded samples of target (borders + interior) and healthy liver."""
    index = [list(FEATURE_NAMES).index(n) for n in names]
    shape = tuple(int(v) for v in cache["shape"])
    spacing = cache["spacing"]
    X, y = [], []
    for z in np.unique(cache["slice"]):
        sel = np.flatnonzero(cache["slice"] == z)
        rows, cols = cache["row"][sel], cache["col"][sel]
        grid = lambda values: _grid(shape, rows, cols, values)
        usable = grid(cache["valid"][sel] & np.isfinite(cache["features"][sel][:, index]).all(axis=1))
        target = grid(cache["target"][sel])
        healthy = grid(~cache["target"][sel] & ~cache["ignore"][sel])   # liver minus every reference tumour
        picked, labels = gc.sample_pixels(target, healthy, usable, spacing, rng, SAMPLES_PER_SLICE, SAMPLES_PER_SLICE)
        lookup = np.full(shape[0] * shape[1], -1, np.int64)
        lookup[rows * shape[1] + cols] = np.arange(sel.size)
        local = lookup[picked]
        X.append(cache["features"][sel][local][:, index])
        y.append(labels)
    return np.vstack(X).astype(float), np.concatenate(y)


def _grid(shape, rows, cols, values) -> np.ndarray:
    grid = np.zeros(shape, dtype=np.asarray(values).dtype)
    grid[rows, cols] = values
    return grid


def evaluate_patient(cache: dict, probability: np.ndarray, fusion: gc.FusionConfig) -> dict:
    """Patient-level scoped scores summed over its pilot slices (whole liver, not a balanced sample)."""
    shape = tuple(int(v) for v in cache["shape"])
    totals = {"tp": 0, "predicted": 0, "reference": 0, "fp": 0, "added": 0}
    for z in np.unique(cache["slice"]):
        sel = np.flatnonzero(cache["slice"] == z)
        rows, cols = cache["row"][sel], cache["col"][sel]
        liver = _grid(shape, rows, cols, np.ones(sel.size, bool))
        baseline = _grid(shape, rows, cols, cache["baseline"][sel])
        valid = _grid(shape, rows, cols, cache["valid"][sel])
        prob = np.full(shape, np.nan)
        prob[rows, cols] = probability[sel]
        fused = gc.fuse(baseline, prob, liver, valid, cache["spacing"], fusion)
        score = gc.scoped_scores(fused["mask"], _grid(shape, rows, cols, cache["target"][sel]),
                                 _grid(shape, rows, cols, cache["ignore"][sel]))
        for key in ("tp", "predicted", "reference", "fp"):
            totals[key] += score[key]
        totals["added"] += int(fused["additions"].sum())
    denominator = totals["predicted"] + totals["reference"]
    return {"dice": 1.0 if denominator == 0 else 2 * totals["tp"] / denominator,
            "recall": totals["tp"] / totals["reference"] if totals["reference"] else float("nan"), **totals}


def develop(run_id: str, workers: int) -> Path:
    manifest = load_manifest(run_id)
    out = run_dir(run_id)
    data_dir, cfg = manifest["data_dir"], manifest["baseline_config"]
    patients = manifest["patients"]
    start = time.perf_counter()
    jobs = [(run_id, p, data_dir, w, cfg) for w in WINDOWS_MM for p in patients]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for path in pool.map(extract_patient, *zip(*jobs)):
                print(f"  características: {Path(path).parent.name}/{Path(path).name}", flush=True)
    else:
        for job in jobs:
            print(f"  características: {Path(extract_patient(*job)).name}", flush=True)
    print(f"Extracción: {time.perf_counter() - start:.0f} s", flush=True)

    rows = []
    baseline_rows = []
    caches = {w: {p["case_id"]: load_cache(_cache_path(run_id, w, p["case_id"])) for p in patients}
              for w in WINDOWS_MM}
    any_cache = caches[WINDOWS_MM[0]]
    for case, cache in any_cache.items():   # unchanged baseline = no additions
        score = evaluate_patient(cache, np.zeros(cache["slice"].size), gc.FusionConfig(threshold=2.0))
        baseline_rows.append({"case_id": case, **score})
    baseline = pd.DataFrame(baseline_rows)
    baseline.to_csv(out / "develop_baseline_per_patient.csv", index=False)

    for (set_name, names), window, C in itertools.product(gc.FEATURE_SETS.items(), WINDOWS_MM, C_VALUES):
        for fold in manifest["folds"]:
            test_case = fold["test"][0]
            rng = np.random.default_rng(SEED + test_case)
            parts = [training_rows(caches[window][c], names, rng) for c in fold["train"]]
            X = np.vstack([p[0] for p in parts])
            y = np.concatenate([p[1] for p in parts])
            if len(np.unique(y)) < 2:
                raise ValueError(f"Fold {fold['fold']}: falta una clase en el entrenamiento.")
            model = gc.LinearModel.fit(X, y, names, C=C)
            cache = caches[window][test_case]
            index = [list(FEATURE_NAMES).index(n) for n in names]
            features = cache["features"][:, index].astype(float)
            usable = cache["valid"] & np.isfinite(features).all(axis=1)
            probability = np.full(features.shape[0], np.nan)
            probability[usable] = model.probability(features[usable])
            for threshold, (opening, area) in itertools.product(THRESHOLDS, CLEANUPS):
                fusion = gc.FusionConfig(threshold=threshold, opening_mm=opening, min_area_mm2=area)
                score = evaluate_patient(cache, probability, fusion)
                rows.append({"feature_set": set_name, "window_mm": window, "C": C, "threshold": threshold,
                             "opening_mm": opening, "min_area_mm2": area, "case_id": test_case,
                             "train_rows": len(y), **score})
        print(f"  {set_name} · ventana {window:g} mm · C={C}: listo", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "develop_per_patient.csv", index=False)
    keys = ["feature_set", "window_mm", "C", "threshold", "opening_mm", "min_area_mm2"]
    means = frame.groupby(keys).agg(mean_dice=("dice", "mean"), mean_recall=("recall", "mean"),
                                    fp_pixels=("fp", "sum"), added=("added", "sum")).reset_index()
    means["delta_dice"] = means.mean_dice - baseline.dice.mean()
    means["delta_recall"] = means.mean_recall - baseline.recall.mean()
    means = means.sort_values(["mean_dice", "mean_recall"], ascending=False)
    means.to_csv(out / "develop_summary.csv", index=False)
    best = means.groupby("feature_set", sort=False).head(1)
    best.to_csv(out / "develop_best_per_feature_set.csv", index=False)
    print(f"\nBaseline: Dice medio {baseline.dice.mean():.4f} · recall medio {baseline.recall.mean():.4f}")
    print("Mejor configuración por conjunto de características (LOPO, cortes piloto):")
    print(best.round(4).to_string(index=False))
    print(f"\nTiempo total: {time.perf_counter() - start:.0f} s")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("manifest", "audit", "develop"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--data-dir", type=Path, default=DEV_DATA)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    if args.command == "manifest":
        build_manifest(args.run_id, args.data_dir.resolve())
    elif args.command == "audit":
        audit(args.run_id)
    else:
        develop(args.run_id, max(1, args.workers))


if __name__ == "__main__":
    main()
