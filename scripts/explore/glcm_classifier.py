"""GLCM tissue classifier (lab): manifest → audit → develop → freeze → local-volumes → test.

Development uses the nine patients of ``data/Selected_database`` with leave-one-patient-out
folds. See «GLCM tissue classification.md» and ``psib.explore.glcm_classifier``.

    python scripts/explore/glcm_classifier.py manifest --run-id dev1
    python scripts/explore/glcm_classifier.py audit    --run-id dev1
    python scripts/explore/glcm_classifier.py develop  --run-id dev1 --workers 4
    python scripts/explore/glcm_classifier.py freeze-best --run-id dev1      # best variant by LOPO
    python scripts/explore/glcm_classifier.py test-sample --run-id dev1 --workers 2
    python scripts/explore/glcm_classifier.py freeze --run-id dev1 --feature-set intensity_glcm   # additions-only
    python scripts/explore/glcm_classifier.py local-volumes --run-id dev1
    python scripts/explore/glcm_classifier.py test --bundle results/glcm_classifier/dev1/bundle.json --output ...
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import subprocess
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
from psib.core.glcm_features import FEATURE_NAMES, FeatureConfig, local_glcm_features

DEV_DATA = ROOT / "data" / "Selected_database"
OUTPUT = ROOT / "results" / "glcm_classifier"
SEED = 2026
TARGET_SLICES = 20        # per patient: evenly spaced over the eligible-lesion z-range, end slices kept
CONTROL_SLICES = 8        # per patient: seeded liver slices without an eligible lesion
SAMPLES_PER_SLICE = 300   # tumour and healthy pixels sampled per pilot slice (per class)
SAMPLES_PER_PATIENT = 12000
CACHE_SCHEMA = 2


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_identity(case, data_dir) -> list[dict]:
    from psib.core.data_io import _pairs
    paths = _pairs(data_dir)[int(case)]
    return [{"path": str(p.resolve()), "bytes": p.stat().st_size,
             "mtime_ns": p.stat().st_mtime_ns} for p in paths]


def code_identity() -> str:
    paths = [Path(__file__), ROOT / "src/psib/core/glcm_features.py", ROOT / "src/psib/core/component_classifier.py",
             ROOT / "src/psib/explore/glcm_classifier.py",
             ROOT / "src/psib/core/preprocessing.py", ROOT / "src/psib/core/segmentation.py",
             ROOT / "src/psib/core/data_io.py", ROOT / "src/psib/core/morphology3d.py"]
    return hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()


def select_target_slices(target, limit=TARGET_SLICES):
    """Represent every eligible lesion, including each lesion's narrow axial end slices."""
    from scipy import ndimage
    components, count = ndimage.label(target, structure=np.ones((3, 3, 3), bool))
    picks = set()
    for obj in ndimage.find_objects(components, count):
        if obj is not None:
            lo, hi = obj[2].start, obj[2].stop - 1
            picks.update((lo, (lo + hi) // 2, hi))
    zs = np.flatnonzero(target.any(axis=(0, 1)))
    if zs.size:
        picks.update(int(z) for z in zs[np.linspace(0, len(zs) - 1, min(limit, len(zs))).round().astype(int)])
    return sorted(picks)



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
# build-devset: enlarge data/Selected_database to N tumour patients (+ tumour-free control)
# ---------------------------------------------------------------------------------------
FULL_DATA = ROOT / "data" / "Task03_Liver"
DEVSET_TUMOUR = 20
DEVSET_CONTROLS = (105,)


def scan_task03(source: Path, cache: Path) -> pd.DataFrame:
    """Eligible-lesion count and tumour volume of every Task03 case (cached in a CSV)."""
    from psib.core.data_io import case_spacing
    if cache.is_file():
        return pd.read_csv(cache)
    rows = []
    for case in list_cases(source):
        labels = load_segmentation(case, source)
        spacing = case_spacing(case, source)
        masks = gc.lesion_masks(labels, spacing)
        rows.append({"case_id": case, "eligible_lesions": sum(l["eligible"] for l in masks.lesions),
                     "small_lesions": sum(not l["eligible"] for l in masks.lesions),
                     "tumour_cm3": float((labels == 2).sum() * np.prod(spacing) / 1000)})
        print(f"  escaneado caso {case:03d}: {rows[-1]['eligible_lesions']} lesiones >=10 mm", flush=True)
    frame = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cache, index=False)
    return frame


def build_devset(target_dir: Path, source: Path, n_tumour: int = DEVSET_TUMOUR) -> Path:
    import shutil
    scan = scan_task03(source, OUTPUT / "devset" / "task03_scan.csv")
    eligible = scan[scan.eligible_lesions > 0].copy()
    eligible["tercile"] = pd.qcut(eligible.tumour_cm3, 3, labels=["small", "medium", "large"])
    present = set(list_cases(target_dir))
    keep = sorted(c for c in present if c in set(eligible.case_id))
    if len(keep) > n_tumour:
        raise ValueError(f"Ya hay {len(keep)} pacientes con tumor; el pedido es {n_tumour}.")
    rng = np.random.default_rng(SEED)
    chosen = list(keep)
    quota = {name: n_tumour // 3 + (1 if i < n_tumour % 3 else 0)
             for i, name in enumerate(["small", "medium", "large"])}
    for name in quota:
        have = int(eligible[eligible.case_id.isin(chosen)].tercile.eq(name).sum())
        pool = sorted(set(eligible[eligible.tercile == name].case_id) - set(chosen) - set(DEVSET_CONTROLS))
        take = max(0, min(quota[name] - have, n_tumour - len(chosen), len(pool)))
        chosen += [int(c) for c in rng.choice(pool, size=take, replace=False)] if take else []
    while len(chosen) < n_tumour:   # a tercile ran short: fill from any tercile
        pool = sorted(set(eligible.case_id) - set(chosen) - set(DEVSET_CONTROLS))
        chosen.append(int(rng.choice(pool)))
    chosen = sorted(chosen)
    for case in chosen + list(DEVSET_CONTROLS):
        for folder in ("imagesTr", "labelsTr"):
            source_file = source / folder / f"liver_{case}.nii.gz"
            target_file = target_dir / folder / source_file.name
            if not target_file.exists():
                shutil.copy2(source_file, target_file)
                print(f"  copiado {folder}/{source_file.name}", flush=True)
            if target_file.stat().st_size != source_file.stat().st_size:
                raise OSError(f"{target_file} no coincide con {source_file} (tamaño distinto).")
    # dataset.json: every pair in the folder, plus the development roles.
    info_path = target_dir / "dataset.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    all_cases = sorted(list_cases(target_dir))
    info["numTraining"] = len(all_cases)
    info["description"] = (f"{len(all_cases)} labeled training cases selected from the 131-case Medical "
                           "Segmentation Decathlon Task03 Liver split.")
    info["training"] = [{"image": f"./imagesTr/liver_{c}.nii.gz", "label": f"./labelsTr/liver_{c}.nii.gz"}
                        for c in all_cases]
    info["development"] = {
        "purpose": "GLCM tissue classifier development (leave-one-patient-out); never used for its final test.",
        "tumourCases": chosen, "controlCases": list(DEVSET_CONTROLS), "seed": SEED,
        "minDiameterMm": gc.MIN_DIAMETER_MM,
        "selection": "kept existing cases with a lesion >= 10 mm; filled by seeded draw per tumour-volume "
                     "tercile of all eligible Task03 cases"}
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    table = eligible[eligible.case_id.isin(chosen)].assign(role="tumour")
    table = pd.concat([table, scan[scan.case_id.isin(DEVSET_CONTROLS)].assign(role="control")])
    table.to_csv(target_dir / "devset.csv", index=False)
    print(f"Desarrollo: {len(chosen)} pacientes con tumor + controles {list(DEVSET_CONTROLS)}")
    print(table.groupby("role").size().to_string())
    return target_dir


# ---------------------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------------------
def build_manifest(run_id: str, data_dir: Path) -> Path:
    out = run_dir(run_id)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise ValueError("Run already has a manifest; use a new --run-id to change inputs.")
    ids = gc.dev_ids(data_dir)
    available = set(list_cases(data_dir))
    missing = [case for case in ids if case not in available]
    if missing:
        raise FileNotFoundError(f"Faltan pacientes de desarrollo en {data_dir}: {missing}")
    rng = np.random.default_rng(SEED)
    patients, lesion_rows = [], []
    for case in ids:
        labels = load_segmentation(case, data_dir)
        shape, spacing = case_geometry(case, data_dir)
        values = sorted(int(v) for v in np.unique(labels))
        if not set(values) <= {0, 1, 2}:
            raise ValueError(f"Caso {case}: etiquetas inesperadas {values}")
        masks = gc.lesion_masks(labels, spacing)
        liver_z = np.flatnonzero((labels > 0).any(axis=(0, 1)))
        picks = select_target_slices(masks.target)
        controls = [int(z) for z in liver_z if not masks.target[:, :, z].any()]
        controls = sorted(int(z) for z in rng.choice(controls, size=min(CONTROL_SLICES, len(controls)), replace=False)) \
            if controls else []
        for lesion in masks.lesions:
            lesion_rows.append({"case_id": case, **lesion})
        patients.append({"case_id": case, "shape": list(shape), "spacing": [float(s) for s in spacing],
                         "labels": values, "eligible_lesions": sum(l["eligible"] for l in masks.lesions),
                         "small_lesions": sum(not l["eligible"] for l in masks.lesions),
                         "target_slices": picks, "control_slices": controls,
                         "sources": source_identity(case, data_dir)})
        print(f"Caso {case:03d}: {patients[-1]['eligible_lesions']} lesiones >=10 mm, "
              f"{patients[-1]['small_lesions']} chicas, {len(picks)}+{len(controls)} cortes piloto", flush=True)
    folds = [{"fold": i, "test": [case], "train": [c for c in ids if c != case]}
             for i, case in enumerate(ids)]
    for fold in folds:
        train = [p for p in patients if p["case_id"] in fold["train"]]
        fold["train_eligible_lesions"] = sum(p["eligible_lesions"] for p in train)
        fold["train_patients_with_targets"] = sum(p["eligible_lesions"] > 0 for p in train)
    manifest = {"created": datetime.now(timezone.utc).isoformat(), "data_dir": str(data_dir),
                "dev_ids": list(ids), "min_diameter_mm": gc.MIN_DIAMETER_MM,
                "lesion_connectivity": gc.LESION_CONNECTIVITY, "diameter": "max axial Feret, voxel centres, mm",
                "seed": SEED, "patients": patients, "folds": folds,
                "baseline_config": baseline_config(), "versions": versions(),
                "code_sha256": code_identity(), "git_revision": git_revision()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pd.DataFrame(lesion_rows).to_csv(out / "lesions.csv", index=False)
    print(f"Manifiesto: {out / 'manifest.json'}")
    return out


def git_revision() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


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
# develop: cached features, leave-one-patient-out comparison of four variants
#   baseline · additions-only (doc rule: baseline survives) · reject-only · refine
# ---------------------------------------------------------------------------------------
WINDOWS_MM = (7.0, 11.0)
C_VALUES = (0.1, 1.0)
THRESHOLDS = (0.6, 0.7, 0.8, 0.9, 0.95, 0.98)
CLEANUPS = ((0.0, 20.0), (0.0, 50.0), (1.0, 20.0), (1.0, 50.0))   # (opening_mm, min_area_mm2)
COMPONENT_C = (0.1, 1.0)
REJECT_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5)
REFINE_TOP = 10           # additions configurations combined with rejection


def _cache_path(run_id: str, window_mm: float, case: int) -> Path:
    return run_dir(run_id) / "cache" / f"window_{window_mm:g}mm" / f"case_{case:03d}.npz"


def extract_patient(run_id: str, patient: dict, data_dir: str, window_mm: float, cfg: dict) -> str:
    """Pilot slices of one patient → npz with per-liver-pixel features, labels and baseline,
    plus one row per baseline component (features use the baselines of slices z−1 and z+1)."""
    from psib.final.pipeline import predict_slice
    path = _cache_path(run_id, window_mm, patient["case_id"])
    config = FeatureConfig(window_mm=window_mm)
    sources = source_identity(patient["case_id"], data_dir)
    if "sources" in patient and sources != patient["sources"]:
        raise ValueError("Source files changed since the manifest; create a new run")
    identity = digest({"schema": CACHE_SCHEMA, "sources": sources, "patient": patient,
                       "features": config.to_dict(), "baseline": cfg, "code": code_identity(),
                       "numpy": np.__version__,
                       "min_diameter": gc.MIN_DIAMETER_MM, "connectivity": gc.LESION_CONNECTIVITY})
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as cached:
                if str(cached["fingerprint"]) == identity:
                    return str(path)
        except (ValueError, KeyError, OSError):
            pass
    case, depth = patient["case_id"], patient["shape"][2]
    pilots = pilot_slices(patient)
    wanted = sorted({z + d for z in pilots for d in (-1, 0, 1) if 0 <= z + d < depth})
    labels3d = load_segmentation(case, Path(data_dir))
    masks = gc.lesion_masks(labels3d, patient["spacing"])
    del labels3d
    baselines, inputs = {}, {}
    for z, hu, labels, spacing in iter_case_slices(case, wanted, Path(data_dir)):
        liver = labels > 0
        baselines[z] = predict_slice(hu, liver, cfg) if liver.any() else np.zeros(liver.shape, bool)
        if z in pilots and liver.any():
            inputs[z] = (hu, liver, spacing)
    pixel = {key: [] for key in ("features", "slice", "row", "col", "target", "ignore", "baseline", "valid",
                                 "component")}
    comp = {key: [] for key in ("slice", "id", "features", "label")}
    shape = None
    for z in sorted(inputs):
        hu, liver, spacing = inputs[z]
        shape = liver.shape
        target, ignore = masks.target[:, :, z], masks.ignore[:, :, z]
        result = local_glcm_features(hu, liver, spacing, config)
        baseline = baselines[z]
        labels2d, count = gc.baseline_components(baseline)
        neighbours = [baselines.get(z - 1), baselines.get(z + 1)]
        comp["slice"].append(np.full(count, z, np.int32))
        comp["id"].append(np.arange(1, count + 1, dtype=np.int32))
        comp["features"].append(gc.component_features(labels2d, count, result.features, spacing, neighbours))
        comp["label"].append(gc.component_labels(labels2d, count, target, ignore))
        rows, cols = np.nonzero(liver)
        pixel["features"].append(np.column_stack([result.features[n][liver] for n in FEATURE_NAMES]).astype(np.float32))
        pixel["slice"].append(np.full(rows.size, z, np.int32))
        pixel["row"].append(rows.astype(np.int32))
        pixel["col"].append(cols.astype(np.int32))
        pixel["component"].append(labels2d[liver].astype(np.int32))
        for key, values in (("target", target), ("ignore", ignore), ("baseline", baseline), ("valid", result.valid)):
            pixel[key].append(values[liver])
    path.parent.mkdir(parents=True, exist_ok=True)
    if not pixel["features"]:
        raise ValueError(f"No liver samples for patient {patient['case_id']}")
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **{key: np.concatenate(value) for key, value in pixel.items()},
                        **{f"comp_{key}": (np.concatenate(value) if value else np.zeros(0)) for key, value in comp.items()},
                        names=np.array(FEATURE_NAMES), spacing=np.array(patient["spacing"]),
                        shape=np.array(shape), feature_config=json.dumps(config.to_dict()),
                        fingerprint=identity)
    temporary.replace(path)
    return str(path)


def load_cache(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        cache = {key: data[key] for key in data.files}
    cache["comp_features"] = cache["comp_features"].reshape(-1, len(gc.COMPONENT_FEATURES))
    return cache


def _grid(shape, rows, cols, values) -> np.ndarray:
    grid = np.zeros(shape, dtype=np.asarray(values).dtype)
    grid[rows, cols] = values
    return grid


def prepare_slices(cache: dict) -> list[dict]:
    """Full-size grids of every pilot slice, built once per patient and reused by every config."""
    shape = tuple(int(v) for v in cache["shape"])
    slices = []
    for z in np.unique(cache["slice"]):
        sel = np.flatnonzero(cache["slice"] == z)
        rows, cols = cache["row"][sel], cache["col"][sel]
        comp_sel = np.flatnonzero(cache["comp_slice"] == z)
        order = np.argsort(cache["comp_id"][comp_sel])
        slices.append({"z": int(z), "sel": sel, "rows": rows, "cols": cols,
                       "liver": _grid(shape, rows, cols, np.ones(sel.size, bool)),
                       **{key: _grid(shape, rows, cols, cache[key][sel])
                          for key in ("baseline", "valid", "target", "ignore", "component")},
                       "comp_index": comp_sel[order]})
    return slices


def training_rows(cache: dict, slices: list[dict], names, rng) -> tuple[np.ndarray, np.ndarray]:
    """Per pilot slice: bounded seeded samples of target (borders + interior) and healthy liver."""
    index = [list(FEATURE_NAMES).index(n) for n in names]
    shape = tuple(int(v) for v in cache["shape"])
    X, y = [], []
    for item in slices:
        sel = item["sel"]
        finite = np.isfinite(cache["features"][sel][:, index]).all(axis=1)
        usable = _grid(shape, item["rows"], item["cols"], cache["valid"][sel] & finite)
        healthy = item["liver"] & ~item["target"] & ~item["ignore"]    # liver minus every reference tumour
        picked, labels = gc.sample_pixels(item["target"], healthy, usable, cache["spacing"], rng,
                                          SAMPLES_PER_SLICE, SAMPLES_PER_SLICE)
        lookup = np.full(shape[0] * shape[1], -1, np.int64)
        lookup[item["rows"] * shape[1] + item["cols"]] = np.arange(sel.size)
        X.append(cache["features"][sel][lookup[picked]][:, index])
        y.append(labels)
    X, y = np.vstack(X).astype(float), np.concatenate(y)
    if len(y) > SAMPLES_PER_PATIENT:
        selected = np.concatenate([rng.choice(np.flatnonzero(y == label),
             size=min(SAMPLES_PER_PATIENT // 2, np.count_nonzero(y == label)), replace=False)
             for label in (0, 1)])
        X, y = X[selected], y[selected]
    return X, y


def evaluate_patient(cache: dict, slices: list[dict], probability: np.ndarray | None,
                     fusion: gc.FusionConfig | None, keep_probability: np.ndarray | None = None,
                     reject_threshold: float = 0.0) -> dict:
    """Patient-level scoped scores summed over its pilot slices (whole liver, not a balanced sample).
    ``probability``/``fusion`` give additions; ``keep_probability`` (per component row of the cache)
    with ``reject_threshold`` removes baseline components (refine / reject-only)."""
    shape = tuple(int(v) for v in cache["shape"])
    totals = {"tp": 0, "predicted": 0, "reference": 0, "fp": 0, "added": 0, "rejected": 0, "rejected_tumour": 0}
    for item in slices:
        additions = None
        if probability is not None and fusion is not None:
            prob = np.full(shape, np.nan)
            prob[item["rows"], item["cols"]] = probability[item["sel"]]
            additions = gc.fuse(item["baseline"], prob, item["liver"], item["valid"], cache["spacing"],
                                fusion)["additions"]
        if keep_probability is not None:
            result = gc.refine(item["baseline"], item["component"], keep_probability[item["comp_index"]],
                               reject_threshold, additions)
            mask = result["mask"]
            totals["rejected"] += int(result["rejected"].sum())
            totals["rejected_tumour"] += int((result["rejected"] & item["target"]).sum())
        else:
            mask = item["baseline"] if additions is None else item["baseline"] | additions
        if additions is not None:
            totals["added"] += int((additions & ~item["baseline"]).sum())
        score = gc.scoped_scores(mask, item["target"], item["ignore"])
        for key in ("tp", "predicted", "reference", "fp"):
            totals[key] += score[key]
    denominator = totals["predicted"] + totals["reference"]
    return {"dice": 1.0 if denominator == 0 else 2 * totals["tp"] / denominator,
            "recall": totals["tp"] / totals["reference"] if totals["reference"] else float("nan"),
            "precision": totals["tp"] / totals["predicted"] if totals["predicted"] else float("nan"), **totals}


def _component_model(caches: dict, train: list[int], C: float) -> tuple[gc.LinearModel | None, np.ndarray]:
    """Fit keep/reject on the training patients' labelled components. Returns ``(None, fill)`` when the
    fold has fewer than two classes: the caller then keeps every component (no rejection)."""
    X = np.vstack([caches[c]["comp_features"] for c in train])
    y = np.concatenate([caches[c]["comp_label"] for c in train])
    use = y >= 0
    X, y = X[use], y[use]
    fill = np.nanmean(X, axis=0) if len(X) else np.zeros(len(gc.COMPONENT_FEATURES))
    if len(np.unique(y)) < 2:
        return None, fill
    X = np.where(np.isfinite(X), X, fill)
    return gc.LinearModel.fit(X, y, gc.COMPONENT_FEATURES, C=C), fill


def _keep_probability(model: gc.LinearModel | None, fill: np.ndarray, cache: dict) -> np.ndarray:
    X = cache["comp_features"]
    if model is None:
        return np.ones(len(X))
    if len(X) == 0:
        return np.zeros(0)
    return model.probability(np.where(np.isfinite(X), X, fill))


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
                print(f"  caracteristicas: {Path(path).parent.name}/{Path(path).name}", flush=True)
    else:
        for job in jobs:
            print(f"  caracteristicas: {Path(extract_patient(*job)).name}", flush=True)
    print(f"Extraccion: {time.perf_counter() - start:.0f} s", flush=True)

    caches = {w: {p["case_id"]: load_cache(_cache_path(run_id, w, p["case_id"])) for p in patients}
              for w in WINDOWS_MM}
    prepared = {w: {case: prepare_slices(cache) for case, cache in caches[w].items()} for w in WINDOWS_MM}
    first = WINDOWS_MM[0]
    rows = []
    for case in caches[first]:
        rows.append({"variant": "baseline", "case_id": case,
                     **evaluate_patient(caches[first][case], prepared[first][case], None, None)})

    # Additions-only (the doc's hybrid): every pixel configuration, leave one patient out.
    probabilities = {}
    for (set_name, names), window, C in itertools.product(gc.FEATURE_SETS.items(), WINDOWS_MM, C_VALUES):
        for fold in manifest["folds"]:
            test_case = fold["test"][0]
            rng = np.random.default_rng(SEED + test_case)
            parts = [training_rows(caches[window][c], prepared[window][c], names, rng) for c in fold["train"]]
            X, y = np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
            if len(np.unique(y)) < 2:
                raise ValueError(f"Fold {fold['fold']}: falta una clase en el entrenamiento.")
            model = gc.LinearModel.fit(X, y, names, C=C)
            cache = caches[window][test_case]
            index = [list(FEATURE_NAMES).index(n) for n in names]
            features = cache["features"][:, index].astype(float)
            usable = cache["valid"] & np.isfinite(features).all(axis=1)
            probability = np.full(features.shape[0], np.nan)
            probability[usable] = model.probability(features[usable])
            probabilities[(set_name, window, C, test_case)] = probability
            for threshold, (opening, area) in itertools.product(THRESHOLDS, CLEANUPS):
                fusion = gc.FusionConfig(threshold=threshold, opening_mm=opening, min_area_mm2=area)
                rows.append({"variant": "additions", "feature_set": set_name, "window_mm": window, "C": C,
                             "threshold": threshold, "opening_mm": opening, "min_area_mm2": area,
                             "case_id": test_case,
                             **evaluate_patient(cache, prepared[window][test_case], probability, fusion)})
        # Persist partial evidence if a long sweep is interrupted. Freeze requires development.json.
        pd.DataFrame(rows).to_csv(out / "develop_partial.csv", index=False)
        print(f"  adiciones {set_name} | ventana {window:g} mm | C={C}: listo", flush=True)

    # Component models (refine): one per window and C, leave one patient out.
    keep, no_model = {}, set()
    for window, comp_C in itertools.product(WINDOWS_MM, COMPONENT_C):
        for fold in manifest["folds"]:
            test_case = fold["test"][0]
            model, fill = _component_model(caches[window], fold["train"], comp_C)
            if model is None:  # one class only in this fold: keep every component
                no_model.add((window, comp_C, test_case))
            keep[(window, comp_C, test_case)] = _keep_probability(model, fill, caches[window][test_case])
            for threshold in REJECT_THRESHOLDS:
                rows.append({"variant": "reject", "window_mm": window, "component_C": comp_C,
                             "reject_threshold": threshold, "case_id": test_case,
                             "component_fallback": (window, comp_C, test_case) in no_model,
                             **evaluate_patient(caches[window][test_case], prepared[window][test_case], None, None,
                                                keep[(window, comp_C, test_case)], threshold)})
    if no_model:
        print(f"  aviso: {len(no_model)} folds sin ambas clases de componente (no se rechaza nada)", flush=True)
    print("  rechazo de componentes: listo", flush=True)

    frame = pd.DataFrame(rows)
    add_keys = ["feature_set", "window_mm", "C", "threshold", "opening_mm", "min_area_mm2"]
    top = (frame[frame.variant == "additions"].groupby(add_keys).dice.mean()
           .sort_values(ascending=False).head(REFINE_TOP).reset_index())
    refine_rows = []
    for config in top.itertuples(index=False):
        fusion = gc.FusionConfig(threshold=config.threshold, opening_mm=config.opening_mm,
                                 min_area_mm2=config.min_area_mm2)
        for comp_C, threshold in itertools.product(COMPONENT_C, REJECT_THRESHOLDS):
            for fold in manifest["folds"]:
                test_case = fold["test"][0]
                w = config.window_mm
                refine_rows.append({
                    "variant": "refine", **{k: getattr(config, k) for k in add_keys}, "component_C": comp_C,
                    "reject_threshold": threshold, "case_id": test_case,
                    "component_fallback": (w, comp_C, test_case) in no_model,
                    **evaluate_patient(caches[w][test_case], prepared[w][test_case],
                                       probabilities[(config.feature_set, w, config.C, test_case)], fusion,
                                       keep[(w, comp_C, test_case)], threshold)})
    print("  refine: listo", flush=True)
    frame = pd.concat([frame, pd.DataFrame(refine_rows)], ignore_index=True)
    frame.to_csv(out / "develop_per_patient.csv", index=False)
    summarize_develop(frame, out)
    (out / "development.json").write_text(json.dumps({"manifest_sha256": digest(manifest),
        "code_sha256": code_identity(), "versions": versions(), "selection_uses_development_only": True}, indent=2))
    print(f"\nTiempo total: {time.perf_counter() - start:.0f} s")
    return out


def summarize_develop(frame: pd.DataFrame, out: Path) -> None:
    config_keys = ["feature_set", "window_mm", "C", "threshold", "opening_mm", "min_area_mm2", "component_C",
                   "reject_threshold"]
    frame = frame.copy()
    for key in config_keys:
        if key not in frame:
            frame[key] = np.nan
    keyed = frame.assign(**{k: frame[k].map(lambda v: "-" if pd.isna(v) else str(v)) for k in config_keys})
    means = (keyed.groupby(["variant"] + config_keys)
             .agg(mean_dice=("dice", "mean"), mean_recall=("recall", "mean"), mean_precision=("precision", "mean"),
                  fp_pixels=("fp", "sum"), added=("added", "sum"), rejected=("rejected", "sum"),
                  rejected_tumour=("rejected_tumour", "sum"), patients=("case_id", "nunique"))
             .reset_index().sort_values("mean_dice", ascending=False))
    base = means[means.variant == "baseline"].iloc[0]
    means["delta_dice"] = means.mean_dice - base.mean_dice
    means["delta_recall"] = means.mean_recall - base.mean_recall
    means.to_csv(out / "develop_summary.csv", index=False)
    best = means.groupby("variant", sort=False).head(1)
    best.to_csv(out / "develop_best_per_variant.csv", index=False)
    additions = means[means.variant == "additions"].groupby("feature_set", sort=False).head(1)
    additions.to_csv(out / "develop_best_per_feature_set.csv", index=False)
    # Per-patient table of the best configuration of every variant.
    tables = []
    for row in best.itertuples(index=False):
        match = keyed[(keyed.variant == row.variant)]
        for key in config_keys:
            match = match[match[key] == getattr(row, key)]
        tables.append(match[["case_id", "dice", "recall", "precision", "fp", "added", "rejected",
                             "rejected_tumour"]].assign(variant=row.variant))
    per_patient = pd.concat(tables).pivot(index="case_id", columns="variant", values=["dice", "precision", "recall"])
    per_patient.to_csv(out / "develop_best_per_patient.csv")
    pd.set_option("display.width", 200)
    print("\nMejor configuracion por variante (LOPO, cortes piloto):")
    print(best[["variant", "feature_set", "window_mm", "C", "threshold", "opening_mm", "min_area_mm2",
                "component_C", "reject_threshold", "mean_dice", "mean_recall", "mean_precision",
                "delta_dice", "delta_recall"]].round(4).to_string(index=False))
    print("\nMejor de cada conjunto de caracteristicas (solo adiciones):")
    print(additions[["feature_set", "window_mm", "C", "threshold", "opening_mm", "min_area_mm2", "mean_dice",
                     "mean_recall", "delta_dice"]].round(4).to_string(index=False))
    print("\nDice por paciente (mejor configuracion de cada variante):")
    print(per_patient["dice"].round(3).to_string())


# ---------------------------------------------------------------------------------------
# freeze: pick the best variant by leave-one-patient-out mean Dice, refit on all patients
# ---------------------------------------------------------------------------------------
def _parse(value):
    if isinstance(value, str):
        if value in ("-", "nan", ""):
            return None
        try:
            return float(value)
        except ValueError:
            return value
    return None if pd.isna(value) else value


def bundle_path(run_id: str) -> Path:
    return run_dir(run_id) / "frozen_bundle.json"


def freeze_best(run_id: str) -> Path:
    manifest = load_manifest(run_id)
    out = run_dir(run_id)
    summary = pd.read_csv(out / "develop_summary.csv", dtype=str)
    for key in ("mean_dice", "mean_recall", "mean_precision", "delta_dice"):
        summary[key] = summary[key].astype(float)
    best = summary.sort_values("mean_dice", ascending=False).iloc[0]
    choice = {k: _parse(best[k]) for k in ("variant", "feature_set", "window_mm", "C", "threshold", "opening_mm",
                                            "min_area_mm2", "component_C", "reject_threshold")}
    variant = choice["variant"]
    ids = [p["case_id"] for p in manifest["patients"]]
    bundle = {"variant": variant, "baseline_config": manifest["baseline_config"], "source_run": run_id,
              "dev_ids": ids, "selection": {"rule": "highest leave-one-patient-out mean Dice on pilot slices",
                                            **choice, "mean_dice": float(best.mean_dice),
                                            "mean_recall": float(best.mean_recall),
                                            "mean_precision": float(best.mean_precision),
                                            "delta_dice": float(best.delta_dice)},
              "versions": versions(), "frozen": datetime.now(timezone.utc).isoformat()}
    if variant != "baseline":
        window = float(choice["window_mm"])
        bundle["feature_config"] = FeatureConfig(window_mm=window).to_dict()
        caches = {c: load_cache(_cache_path(run_id, window, c)) for c in ids}
        if variant in ("additions", "refine"):
            names = gc.FEATURE_SETS[choice["feature_set"]]
            rng = np.random.default_rng(SEED)
            parts = [training_rows(caches[c], prepare_slices(caches[c]), names, rng) for c in ids]
            X, y = np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
            bundle["model"] = gc.LinearModel.fit(X, y, names, C=float(choice["C"])).to_dict()
            bundle["fusion"] = {"threshold": float(choice["threshold"]), "opening_mm": float(choice["opening_mm"]),
                                "min_area_mm2": float(choice["min_area_mm2"])}
            bundle["feature_set"] = choice["feature_set"]
        if variant in ("reject", "refine"):
            model, fill = _component_model(caches, ids, float(choice["component_C"]))
            if model is None:
                raise ValueError("Los componentes de desarrollo no tienen ambas clases: no se puede congelar.")
            bundle["component_model"] = {"model": model.to_dict(), "fill": fill.tolist(),
                                         "reject_threshold": float(choice["reject_threshold"])}
    path = gc.save_bundle(bundle_path(run_id), bundle)
    print(f"Congelado: variante {variant} -> {path}")
    print(json.dumps(bundle["selection"], indent=2))
    return path


# ---------------------------------------------------------------------------------------
# test: frozen variant vs baseline on whole volumes of unseen Task03 patients
# ---------------------------------------------------------------------------------------
N_TEST = 30
MIN_TUMOUR_PX = 20   # same slice rule as scripts/final/select_slices_2d.py (min_tumor_pixels)


def test_cases(source: Path, exclude: set[int], n: int) -> list[int]:
    pool = sorted(set(list_cases(source)) - exclude)
    rng = np.random.default_rng(SEED)
    return sorted(int(c) for c in rng.choice(pool, size=min(n, len(pool)), replace=False))


def test_case(case: int, data_dir: str, bundle_file: str) -> dict:
    """Whole-volume 3D scores of one patient (every liver slice), baseline vs frozen variant."""
    from psib.final.pipeline import predict_slice
    start = time.perf_counter()
    bundle = gc.load_bundle(Path(bundle_file))
    cfg = bundle["baseline_config"]
    data_dir = Path(data_dir)
    labels3d = load_segmentation(case, data_dir)
    shape, spacing = case_geometry(case, data_dir)
    masks = gc.lesion_masks(labels3d, spacing)
    depth = labels3d.shape[2]
    liver_z = [int(z) for z in np.flatnonzero((labels3d > 0).any(axis=(0, 1)))]
    del labels3d
    counts = {f"{name}_{key}": 0 for name in ("baseline", "glcm")
              for key in ("tp", "pred", "tp_scoped", "pred_scoped", "fp_scoped", "tp_2d", "pred_2d")}
    counts.update(tumour_voxels=0, target_voxels=0, added=0, rejected=0, rejected_tumour=0,
                  tumour_slices=0, tumour_2d=0)
    slice_dice = {"baseline": [], "glcm": []}
    zeros = None
    baselines: dict[int, np.ndarray] = {}

    def neighbour(z):
        if z < 0 or z >= depth:
            return None
        return baselines.get(z, zeros)

    def score(z, hu, labels, sp):
        liver, tumour = labels > 0, labels == 2
        target, ignore = masks.target[:, :, z], masks.ignore[:, :, z]
        base = baselines[z]
        result = gc.predict_with_context(hu, liver, sp, bundle, base, [neighbour(z - 1), neighbour(z + 1)])
        counts["tumour_voxels"] += int(tumour.sum())
        counts["target_voxels"] += int(target.sum())
        counts["added"] += int(result["additions"].sum())
        counts["rejected"] += int(result["rejected"].sum())
        counts["rejected_tumour"] += int((result["rejected"] & tumour).sum())
        on_tumour_slice = int(tumour.sum()) >= MIN_TUMOUR_PX   # slices the 2D report would pick from
        if on_tumour_slice:
            counts["tumour_slices"] += 1
            counts["tumour_2d"] += int(tumour.sum())
        for name, mask in (("baseline", base), ("glcm", result["mask"])):
            counts[f"{name}_tp"] += int((mask & tumour).sum())
            counts[f"{name}_pred"] += int(mask.sum())
            scoped = gc.scoped_scores(mask, target, ignore)
            counts[f"{name}_tp_scoped"] += scoped["tp"]
            counts[f"{name}_pred_scoped"] += scoped["predicted"]
            counts[f"{name}_fp_scoped"] += scoped["fp"]
            if on_tumour_slice:
                tp, pred = int((mask & tumour).sum()), int(mask.sum())
                counts[f"{name}_tp_2d"] += tp
                counts[f"{name}_pred_2d"] += pred
                slice_dice[name].append(2 * tp / (pred + int(tumour.sum())))

    pending = None
    for z, hu, labels, sp in iter_case_slices(case, liver_z, data_dir):
        liver = labels > 0
        zeros = np.zeros(liver.shape, bool) if zeros is None else zeros
        baselines[z] = predict_slice(hu, liver, cfg) if liver.any() else zeros
        if pending is not None:
            score(*pending)
        pending = (z, hu, labels, sp)
        for old in [k for k in baselines if k < z - 2]:
            del baselines[old]
    if pending is not None:
        score(*pending)

    row = {"case_id": case, "slices": len(liver_z), "seconds": round(time.perf_counter() - start, 1), **counts}
    for name in ("baseline", "glcm"):
        total = counts[f"{name}_pred"] + counts["tumour_voxels"]
        row[f"{name}_dice"] = 1.0 if total == 0 else 2 * counts[f"{name}_tp"] / total
        row[f"{name}_recall"] = counts[f"{name}_tp"] / counts["tumour_voxels"] if counts["tumour_voxels"] else np.nan
        row[f"{name}_precision"] = counts[f"{name}_tp"] / counts[f"{name}_pred"] if counts[f"{name}_pred"] else np.nan
        total = counts[f"{name}_pred_scoped"] + counts["target_voxels"]
        row[f"{name}_dice_scoped"] = 1.0 if total == 0 else 2 * counts[f"{name}_tp_scoped"] / total
        # 2D, like the report: only slices with >= MIN_TUMOUR_PX tumour pixels
        total = counts[f"{name}_pred_2d"] + counts["tumour_2d"]
        row[f"{name}_dice_2d_pooled"] = 2 * counts[f"{name}_tp_2d"] / total if total else np.nan
        row[f"{name}_dice_2d_slice_mean"] = float(np.mean(slice_dice[name])) if slice_dice[name] else np.nan
    return row


def run_test(run_id: str, source: Path, workers: int, n: int = N_TEST) -> Path:
    from scipy.stats import wilcoxon
    out = run_dir(run_id) / "test"
    out.mkdir(parents=True, exist_ok=True)
    bundle_file = bundle_path(run_id)
    bundle = gc.load_bundle(bundle_file)
    exclude = set(bundle["dev_ids"]) | set(list_cases(DEV_DATA))
    cases = test_cases(source, exclude, n)
    (out / "test_manifest.json").write_text(json.dumps(
        {"cases": cases, "source": str(source), "excluded": sorted(exclude), "seed": SEED,
         "bundle_sha256": bundle["sha256"], "variant": bundle["variant"],
         "scope": "whole volume, every slice with reference liver; reference liver mask as ROI; "
                  "no 3D post-processing"}, indent=2), encoding="utf-8")
    print(f"Test: {len(cases)} pacientes {cases}\nVariante congelada: {bundle['variant']}", flush=True)
    done = {}
    partial = out / "test_per_case.csv"
    if partial.is_file():   # resume
        done = {int(r["case_id"]): r for r in pd.read_csv(partial).to_dict("records")}
    todo = [c for c in cases if c not in done]
    rows = list(done.values())
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(test_case, c, str(source), str(bundle_file)): c for c in todo}
        from concurrent.futures import as_completed
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            pd.DataFrame(rows).sort_values("case_id").to_csv(partial, index=False)
            print(f"  caso {row['case_id']:03d}: Dice {row['baseline_dice']:.3f} -> {row['glcm_dice']:.3f}, 2D {row['baseline_dice_2d_pooled']:.3f} -> "
                  f"{row['glcm_dice_2d_pooled']:.3f} "
                  f"({row['slices']} cortes, {row['seconds']:.0f} s)", flush=True)
    frame = pd.DataFrame(rows).sort_values("case_id")
    frame.to_csv(partial, index=False)
    with_tumour = frame[frame.tumour_voxels > 0]
    lines = []
    for label, column in (("Dice 3D (todo el tumor)", "dice"), ("Dice 3D (tumores >=10 mm, chicos ignorados)",
                                                                 "dice_scoped"),
                          ("Dice 2D (cortes con tumor, pixeles sumados por paciente)", "dice_2d_pooled"),
                          ("Dice 2D (promedio por corte con tumor)", "dice_2d_slice_mean"),
                          ("Sensibilidad", "recall"), ("Precision", "precision")):
        b, g = with_tumour[f"baseline_{column}"], with_tumour[f"glcm_{column}"]
        line = {"metric": label, "baseline_mean": b.mean(), "glcm_mean": g.mean(), "delta": (g - b).mean(),
                "baseline_median": b.median(), "glcm_median": g.median(),
                "improved": int((g > b + 1e-9).sum()), "worse": int((g < b - 1e-9).sum())}
        diff = (g - b).dropna()
        line["wilcoxon_p"] = float(wilcoxon(diff).pvalue) if (diff.abs() > 1e-12).sum() >= 5 else np.nan
        lines.append(line)
    summary = pd.DataFrame(lines)
    summary.to_csv(out / "test_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\nPacientes con tumor: {len(with_tumour)} de {len(frame)}")
    print(summary.round(4).to_string(index=False))
    return out


def selected_configuration(run_id, feature_set="intensity_glcm"):
    out = run_dir(run_id)
    metadata = json.loads((out / "development.json").read_text())
    manifest = load_manifest(run_id)
    if metadata["manifest_sha256"] != digest(manifest) or metadata["code_sha256"] != code_identity():
        raise ValueError("Development outputs no longer match manifest/code; rerun develop")
    frame = pd.read_csv(out / "develop_summary.csv", dtype={"feature_set": str, "variant": str})
    if "variant" in frame:      # round 2: the summary also holds reject/refine rows
        frame = frame[frame.variant == "additions"]
    choices = frame[frame.feature_set == feature_set]
    if choices.empty:
        raise ValueError(f"No development results for {feature_set}")
    improving = choices[(choices.delta_dice > 0) & (choices.delta_recall > 0)]
    best = (improving if len(improving) else choices).sort_values(
        ["mean_dice", "mean_recall"], ascending=False).iloc[0].to_dict()
    best = {k: v for k, v in ((k, _parse(v) if k not in ("variant", "feature_set") else v)
                              for k, v in best.items()) if v is not None}
    best["development_gate_met"] = bool(len(improving))
    return best


def fit_bundle(run_id, selection, excluded_case=None):
    manifest = load_manifest(run_id)
    names = gc.FEATURE_SETS[selection["feature_set"]]
    ids = [c for c in manifest["dev_ids"] if c != excluded_case]
    rng = np.random.default_rng(SEED + (excluded_case or 0))
    parts = []
    for patient in manifest["patients"]:
        if patient["case_id"] not in ids:
            continue
        path = extract_patient(run_id, patient, manifest["data_dir"], selection["window_mm"], manifest["baseline_config"])
        cache = load_cache(Path(path))
        parts.append(training_rows(cache, prepare_slices(cache), names, rng))
    X, y = np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    if len(np.unique(y)) != 2:
        raise ValueError("Training requires both qualifying-tumor and healthy samples")
    model = gc.LinearModel.fit(X, y, names, C=selection["C"])
    return {"model": model.to_dict(), "feature_config": FeatureConfig(window_mm=selection["window_mm"]).to_dict(),
            "fusion": gc.FusionConfig(**{k: selection[k] for k in ("threshold", "opening_mm", "min_area_mm2")}).to_dict(),
            "baseline_config": manifest["baseline_config"], "development_ids": manifest["dev_ids"],
            "training_ids": ids, "excluded_case": excluded_case, "versions": versions(),
            "code_sha256": code_identity(), "manifest_sha256": digest(manifest), "selection": selection,
            "scope": {"reference_min_diameter_mm": gc.MIN_DIAMETER_MM, "connectivity": gc.LESION_CONNECTIVITY,
                      "diameter": "maximum axial Feret between voxel centers", "prediction_size_filter": False},
            "training_rows": len(y), "seed": SEED, "created": datetime.now(timezone.utc).isoformat()}


def freeze(run_id, feature_set="intensity_glcm"):
    selection = selected_configuration(run_id, feature_set)
    bundle = fit_bundle(run_id, selection)
    destination = run_dir(run_id) / "bundle.json"
    if destination.exists():
        raise ValueError("Frozen bundle already exists; use a new run rather than overwrite it")
    gc.save_bundle(destination, bundle)
    gc.load_bundle(destination)
    print(f"Frozen model: {destination}; development gate met: {selection['development_gate_met']}", flush=True)
    return destination


def local_volumes(run_id, feature_set="intensity_glcm", cases=None):
    from psib.explore.glcm_evaluation import evaluate_volume, write_report
    manifest = load_manifest(run_id)
    selection = selected_configuration(run_id, feature_set)
    ids = list(manifest["dev_ids"] if cases is None else cases)
    if not ids or set(ids) - set(manifest["dev_ids"]):
        raise ValueError("Local evaluation requires development patient IDs")
    output = run_dir(run_id) / "local_volumes" / feature_set
    for case in ids:
        bundle = fit_bundle(run_id, selection, excluded_case=case)
        assert case not in bundle["training_ids"]
        folder = output / f"case_{case:03d}"
        receipt = evaluate_volume(case, manifest["data_dir"], bundle, folder)
        gc.save_bundle(folder / "fold_bundle.json", bundle)
        (folder / "receipt.json").write_text(json.dumps(receipt, indent=2))
        print(f"Local volume {case}: {receipt['seconds']:.1f}s", flush=True)
    write_report(output, ids, {"evaluation_kind": "local development, patient-excluded models; settings tuned locally",
                             "selection": selection, "code_sha256": code_identity()})
    return output


def test_volumes(bundle_path, data_dir, output, cases=None):
    from psib.explore.glcm_evaluation import evaluate_volume, write_report, validate_test_ids
    bundle = gc.load_bundle(Path(bundle_path))
    available = list_cases(data_dir)
    ids = list(available if cases is None else cases)
    validate_test_ids(ids, bundle["development_ids"])
    if set(ids) - set(available):
        raise ValueError("Some requested test patients have no CT/mask pair")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    test_manifest = {"bundle_sha256": bundle["sha256"], "case_ids": ids,
                     "sources": {str(c): source_identity(c, data_dir) for c in ids}, "versions": versions()}
    marker = output / "test_manifest.json"
    if marker.exists() and json.loads(marker.read_text()) != test_manifest:
        raise ValueError("Test output belongs to different inputs; select a new output directory")
    marker.write_text(json.dumps(test_manifest, indent=2))
    for case in ids:
        folder = output / f"case_{case:03d}"
        receipt_path = folder / "receipt.json"
        if receipt_path.exists():
            print(f"Already evaluated test patient {case}", flush=True)
            continue
        receipt = evaluate_volume(case, data_dir, bundle, folder)
        receipt_path.write_text(json.dumps(receipt, indent=2))
        print(f"Test volume {case}: {receipt['seconds']:.1f}s", flush=True)
    return write_report(output, ids, {"evaluation_kind": "held-out patients, frozen model",
                                     "bundle_sha256": bundle["sha256"]})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build-devset", "manifest", "audit", "develop", "freeze-best",
                                            "test-sample", "freeze", "local-volumes", "test"))
    parser.add_argument("--run-id", help="obligatorio salvo para build-devset")
    parser.add_argument("--data-dir", type=Path, default=DEV_DATA)
    parser.add_argument("--source", type=Path, default=FULL_DATA, help="build-devset: carpeta Task03 completa")
    parser.add_argument("--n-tumour", type=int, default=DEVSET_TUMOUR)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--n-test", type=int, default=N_TEST)
    parser.add_argument("--feature-set", choices=tuple(gc.FEATURE_SETS), default="intensity_glcm")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cases", nargs="+", type=int)
    sys.stdout.reconfigure(errors="replace")
    args = parser.parse_args()
    if args.command not in ("build-devset", "test") and not args.run_id:
        parser.error("--run-id es obligatorio")
    if args.command == "test" and (args.bundle is None or args.output is None):
        parser.error("test requires --bundle and --output")
    if args.command == "build-devset":
        build_devset(args.data_dir.resolve(), args.source.resolve(), args.n_tumour)
    elif args.command == "manifest":
        build_manifest(args.run_id, args.data_dir.resolve())
    elif args.command == "audit":
        audit(args.run_id)
    elif args.command == "develop":
        develop(args.run_id, max(1, args.workers))
    elif args.command == "freeze-best":
        freeze_best(args.run_id)
    elif args.command == "test-sample":
        run_test(args.run_id, args.source.resolve(), args.workers, args.n_test)
    elif args.command == "freeze":
        freeze(args.run_id, args.feature_set)
    elif args.command == "local-volumes":
        local_volumes(args.run_id, args.feature_set, args.cases)
    else:
        test_volumes(args.bundle, args.data_dir.resolve(), args.output, args.cases)


if __name__ == "__main__":
    main()
