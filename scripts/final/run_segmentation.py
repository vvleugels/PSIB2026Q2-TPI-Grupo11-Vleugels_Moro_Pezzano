"""Final 2D run of the TPI: segment the selected axial slices with the chosen method.

Only the final method (psib.final.pipeline) is used. Parameter sweeps, edge-operator
analysis and experimental detectors live in scripts/explore/run_segmentation_lab.py,
which reuses the helpers defined here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import yaml

from psib.core.config import load_config
from psib.core.data_io import iter_case_slices
from psib.core.metrics import dice_score, iou_score, reference_coverage
from psib.core.preprocessing import normalize_slice_hu, prepare_enhanced_slice
from psib.core.segmentation import _validate_settings, segment_slice
from psib.final.pipeline import ensure_final_config, predict_slice
from scripts.final.select_slices_2d import selection_file, selection_scope


COUNT_COLUMNS = ["pred_area", "reference_area", "intersection", "union"]
RUN_ID_PATTERN = r"[A-Za-z0-9_-]+"


def prepare_image(hu, cfg, *, liver_mask=None):
    """Normalize, denoise, then enhance one full-size slice for analysis."""
    return prepare_enhanced_slice(hu, cfg, liver_mask=liver_mask)


def processed_image_title(cfg):
    """Describe the denoising and equalization stages applied to the panel."""
    preprocessing = cfg.get("preprocessing", {})
    denoising = preprocessing.get("denoising", {})
    enhancement = preprocessing.get("enhancement", {})
    denoising_method = str(denoising.get("method", "gaussian")).lower()
    enhancement_method = str(enhancement.get("method", "clahe")).lower()
    if enhancement_method == "histogram_equalization":
        equalization_label = "histogram equalization"
    elif enhancement_method == "clahe":
        equalization_label = "CLAHE"
    else:
        equalization_label = None
    if equalization_label:
        if denoising_method == "none":
            return f"Equalized (no denoising; {equalization_label})"
        return f"Denoised + {equalization_label}"
    return "No denoising" if denoising_method == "none" else "Denoised"


def final_configuration(cfg):
    """The single configuration record of a final run (id cfg_000)."""
    window = cfg.get("preprocessing", {}).get("hu_window", {})
    settings = _validate_settings(cfg.get("segmentation", {}))
    threshold_hu = None
    if window.get("enabled", True) and settings["method"] == "global":
        center, width = float(window.get("center", 60)), float(window.get("width", 400))
        threshold_hu = center - width / 2 + width * settings["threshold"]
    return {"configuration_id": "cfg_000", **settings, "threshold_hu": threshold_hu}


def read_selection(path):
    if not path.is_file():
        raise FileNotFoundError("Falta selected_cases_slices.csv. Ejecute scripts/final/select_slices_2d.py con las rutas de esta configuración.")
    frame = pd.read_csv(path)
    if frame.empty or not {"case_id", "slice_index"}.issubset(frame.columns):
        raise ValueError("La selección debe tener filas y columnas case_id y slice_index.")
    for column in ("case_id", "slice_index"):
        values = pd.to_numeric(frame[column], errors="coerce")
        if (not np.isfinite(values.to_numpy(dtype=float)).all() or (values < 0).any()
                or (values % 1 != 0).any() or pd.api.types.is_bool_dtype(values.dtype)):
            raise ValueError(f"{column} debe contener enteros no negativos.")
        frame[column] = values.astype(np.int64)
    if frame.duplicated(["case_id", "slice_index"]).any():
        raise ValueError("La selección contiene pares case_id/slice_index duplicados.")
    return frame


def scores_from_counts(pred_area, reference_area, intersection, union):
    total = pred_area + reference_area
    return (2 * intersection / total if total else 1.0,
            intersection / union if union else 1.0)


def aggregate_metrics(slices):
    """Pool pixel counts within each case; summarize equally weighted cases."""
    cases = slices.groupby(["configuration_id", "case_id"], sort=True).agg(
        n_slices=("slice_index", "size"), **{key: (key, "sum") for key in COUNT_COLUMNS}).reset_index()
    scores = [scores_from_counts(*(getattr(row, key) for key in COUNT_COLUMNS))
              for row in cases.itertuples(index=False)]
    cases["dice"], cases["iou"] = np.asarray(scores).T
    cases["reference_coverage"] = cases.intersection / cases.reference_area.replace(0, np.nan)
    summary = cases.groupby("configuration_id", sort=True).agg(
        n_cases=("case_id", "size"), dice_mean=("dice", "mean"),
        dice_std=("dice", lambda x: x.std(ddof=0)), iou_mean=("iou", "mean"),
        iou_std=("iou", lambda x: x.std(ddof=0)),
        reference_coverage_mean=("reference_coverage", "mean"),
        reference_coverage_n_cases=("reference_coverage", "count")).reset_index()
    return cases, summary


def slice_row(configuration_id, case_id, k, prediction, reference):
    """Pixel counts and scores of one slice (the rows of metrics_per_slice.csv)."""
    return {"configuration_id": configuration_id, "case_id": case_id, "slice_index": k,
            "pred_area": int(prediction.sum()), "reference_area": int(reference.sum()),
            "intersection": int(np.count_nonzero(prediction & reference)),
            "union": int(np.count_nonzero(prediction | reference)),
            "dice": dice_score(prediction, reference), "iou": iou_score(prediction, reference),
            "reference_coverage": reference_coverage(prediction, reference)}


def export_slice_comparison(out, configuration_id, case_id, k, original, denoised,
                            operator, response, reference, prediction, *,
                            watershed_labels=None, watershed_prediction=None,
                            sharpened=None, alpha=0.5, processed_title="Denoised",
                            original_title="Original (HU window)"):
    """Save the prediction (.npy) and a composite figure for one slice.

    ``original`` is the normalized CT slice; ``denoised`` is the filtered slice
    used by segmentation. ``operator`` is "none" in the final flow; the lab
    passes sobel/prewitt/laplace with their responses.
    """
    directory = out / "predictions" / configuration_id
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"case_{case_id:03d}_slice_{k:03d}"
    np.save(directory / f"{stem}.npy", prediction, allow_pickle=False)
    if watershed_prediction is not None:
        np.save(directory / f"{stem}_watershed.npy", watershed_prediction, allow_pickle=False)
    if sharpened is not None:
        np.save(directory / f"{stem}_sharpened.npy", sharpened, allow_pickle=False)

    common = [(original, original_title, "gray", (0, 1)),
              (denoised, processed_title, "gray", (0, 1))]
    if operator == "sobel":
        panels = common + [
            (response, "Sobel gradient", "magma", (0, max(float(np.percentile(response, 99)), 1e-6))),
            (prediction, "Final mask (before watershed)", "gray", (0, 1)),
            (reference, "Tumor reference", "gray", (0, 1)),
            (watershed_prediction, "Watershed prediction", "gray", (0, 1)),
        ]
    elif operator == "prewitt":
        panels = common + [
            (response, "Prewitt gradient", "magma",
             (0, max(float(np.percentile(response, 99)), 1e-6))),
            (reference, "Tumor reference", "gray", (0, 1)),
            (prediction, "Prediction", "gray", (0, 1)),
        ]
    elif operator == "laplace":
        laplace_limit = max(float(np.percentile(np.abs(response), 99)), 1e-6)
        panels = common + [
            (response, "Laplacian response", "coolwarm", (-laplace_limit, laplace_limit)),
            (sharpened, f"Laplacian sharpen · α={alpha:g}", "gray", (0, 1)),
            (reference, "Tumor reference", "gray", (0, 1)),
            (prediction, "Prediction", "gray", (0, 1)),
        ]
    else:
        panels = common + [
            (reference, "Tumor reference", "gray", (0, 1)),
            (prediction, "Prediction", "gray", (0, 1)),
        ]
    panels = [(array, title, cmap, limits) for array, title, cmap, limits in panels if array is not None]
    # Object-oriented Agg figure (no pyplot state) with axes off from the start: no tick
    # computation and no tight_layout pass, which dominated the cost of each slice figure.
    figure = Figure(figsize=(10, 10))
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3)
    for ax in axes.flat:
        ax.set_axis_off()
    try:
        for ax, (array, title, cmap, limits) in zip(axes.flat, panels):
            kwargs = {} if limits is None else {"vmin": limits[0], "vmax": limits[1]}
            ax.imshow(array.T, cmap=cmap, origin="lower", **kwargs)
            ax.set_title(title)
        details = f"Dice={dice_score(prediction, reference):.4f}; IoU={iou_score(prediction, reference):.4f}"
        coverage = reference_coverage(prediction, reference)
        details += (f"; Ref. coverage={coverage:.1%}" if np.isfinite(coverage)
                    else "; Ref. coverage=N/A (no tumor reference)")
        if watershed_prediction is not None:
            details += f"; watershed Dice={dice_score(watershed_prediction, reference):.4f}"
        figure.suptitle(f"Case {case_id} / slice {k} / {configuration_id} / {operator} — {details}")
        figure.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.93, wspace=0.05, hspace=0.12)
        figure.savefig(directory / f"{stem}_{operator}.png", dpi=100)
    finally:
        figure.clear()


def _metadata(config_path, run_id, sweep, interpretation=None):
    dependencies = {name: version(name) for name in
                    ("numpy", "scipy", "scikit-image", "nibabel", "matplotlib", "pandas", "PyYAML")}
    revision, dirty = None, None
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True))
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"status": "running", "arguments": {"config": str(config_path), "run_id": run_id,
                                                "sweep": sweep},
            "started_at": datetime.now(timezone.utc).isoformat(), "python": sys.version,
            "dependencies": dependencies, "git_revision": revision, "git_dirty": dirty,
            "interpretation": interpretation or "Exploratory metrics on reference-selected slices, not full volumes."}


def _write_status(out, state):
    temporary = out / "run.json.tmp"
    temporary.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(out / "run.json")


def start_run_folder(cfg, config_path, run_id, sweep=False):
    """Create results/segmentation/<run_id> exclusively and write the shared run files."""
    if not re.fullmatch(RUN_ID_PATTERN, run_id):
        raise ValueError("run-id solo admite letras ASCII, números, guiones y guiones bajos.")
    out = Path(cfg["_output_dir"]) / "segmentation" / run_id
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir()  # Exclusive: never overwrite a previous run, even a failed one.
    return out


def run_experiment(config_path, run_id, sweep=False, *, predictor=None):
    """Final 2D run. ``predictor(hu, liver, spacing) -> mask`` lets the lab reuse this
    runner with another method; by default the final pipeline is used."""
    if sweep:
        raise ValueError("El flujo final no hace barridos; use scripts/explore/run_segmentation_lab.py --sweep.")
    cfg = load_config(config_path)
    custom_predictor = predictor is not None
    if not custom_predictor:
        ensure_final_config(cfg)
    out = start_run_folder(cfg, config_path, run_id)
    state = {"status": "running", "arguments": {"config": str(config_path), "run_id": run_id, "sweep": False}}
    _write_status(out, state)
    context = "preparación"
    try:
        state.update(_metadata(config_path, run_id, False))
        _write_status(out, state)
        record = final_configuration(cfg)
        cid = record["configuration_id"]
        settings = {key: value for key, value in record.items() if key not in ("configuration_id", "threshold_hu")}
        effective = {key: value for key, value in cfg.items() if not key.startswith("_")}
        effective["preprocessing_scope"] = "liver"
        effective["segmentation"] = _validate_settings(cfg.get("segmentation", {}))
        (out / "effective_config.yaml").write_text(yaml.safe_dump(effective, sort_keys=False), encoding="utf-8")
        whole_volumes = selection_scope(cfg) == "all"
        if whole_volumes:
            state["interpretation"] = ("Whole volumes without selection: every slice with reference liver "
                                       "of every case. Per-case scores pool those slices (3D Dice over the "
                                       "liver slices). No per-slice figures are exported.")
            _write_status(out, state)
        source = selection_file(cfg)
        selected = read_selection(source)
        shutil.copyfile(source, out / "selected_cases_slices.csv")
        pd.DataFrame([record]).to_csv(out / "configurations.csv", index=False)
        window = cfg.get("preprocessing", {}).get("hu_window", {})
        title = processed_image_title(cfg)
        original_title = "Original (HU window)" if window.get("enabled", True) else "Original (liver intensity range)"
        rows = []
        for case_id, group in selected.groupby("case_id", sort=True):
            case_id = int(case_id)
            indices = sorted(int(k) for k in group.slice_index)  # sorted: sequential gzip reads
            context = f"caso {case_id}, cortes {indices}"
            for k, hu, labels, spacing in iter_case_slices(case_id, indices, cfg["data_dir"]):
                context = f"caso {case_id}, corte {k}"
                liver, reference = labels > 0, labels == 2
                original = normalize_slice_hu(hu, window, liver_mask=liver)
                image = prepare_image(hu, cfg, liver_mask=liver)
                # Final method = segment the prepared image (same as psib.final.pipeline.predict_slice).
                prediction = (predictor(hu, liver, spacing) if custom_predictor
                              else predict_slice(hu, liver, cfg, settings, spacing))
                rows.append(slice_row(cid, case_id, k, prediction, reference))
                if whole_volumes:   # thousands of slices: tables only
                    continue
                export_slice_comparison(out, cid, case_id, k, original, image, "none", None,
                                        reference, prediction, processed_title=title,
                                        original_title=original_title)
            print(f"Evaluado caso {case_id}", flush=True)
        context = "agregación y exportación de tablas"
        slices = pd.DataFrame(rows).sort_values(["configuration_id", "case_id", "slice_index"])
        cases, summary = aggregate_metrics(slices)
        for name, frame in (("metrics_per_slice", slices), ("metrics_per_case", cases), ("summary", summary)):
            frame.to_csv(out / f"{name}.csv", index=False)
        if whole_volumes:
            # Same slice rule as the 2D selection (min_tumor_pixels): comparable with the 2D runs.
            min_tumor = int(cfg.get("selection", {}).get("min_tumor_pixels", 20))
            tumor_slices = slices[slices.reference_area >= min_tumor]
            if not tumor_slices.empty:
                tumor_cases, tumor_summary = aggregate_metrics(tumor_slices)
                tumor_cases.to_csv(out / "metrics_per_case_tumor_slices.csv", index=False)
                tumor_summary.to_csv(out / "summary_tumor_slices.csv", index=False)
        state.update(status="completed", n_cases=int(selected.case_id.nunique()),
                     n_slices=len(selected), n_configurations=1,
                     finished_at=datetime.now(timezone.utc).isoformat())
        _write_status(out, state)
    except Exception as exc:
        state.update(status="failed", context=context, error=f"{type(exc).__name__}: {exc}",
                     finished_at=datetime.now(timezone.utc).isoformat())
        _write_status(out, state)
        raise RuntimeError(f"Ejecución fallida ({context}): {exc}. Estado: {out / 'run.json'}") from exc
    print(f"Ejecución completa: {out}", flush=True)
    return out


def main():
    def interrupted(signum, frame):
        raise RuntimeError(f"Proceso interrumpido por señal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    try:
        run_experiment(args.config.resolve(), args.run_id)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
