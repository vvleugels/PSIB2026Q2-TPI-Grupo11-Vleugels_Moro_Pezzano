"""Full-volume evaluation for frozen additive GLCM models (no fitting here)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from psib.core.data_io import case_geometry, iter_case_slices, load_segmentation
from psib.explore import glcm_classifier as gc


def validate_test_ids(case_ids, development_ids):
    overlap = set(case_ids) & set(development_ids)
    if overlap:
        raise ValueError(f"Test patients overlap development patients: {sorted(overlap)}")
    if not case_ids:
        raise ValueError("No paired test cases found")


def volume_scores(prediction, labels, spacing, masks):
    """Ignore only known small reference lesions; healthy false positives remain counted."""
    scoped = prediction & ~masks.ignore
    score = gc.scoped_scores(prediction, masks.target, masks.ignore, float(np.prod(spacing)))
    refs, _ = ndimage.label(labels == 2, structure=np.ones((3, 3, 3), bool))
    ref_sizes = np.bincount(refs.ravel())
    covered = np.bincount(refs[scoped], minlength=len(ref_sizes))
    lesions = []
    for lesion in masks.lesions:
        if not lesion["eligible"]:
            continue
        ref_id = lesion["component_id"]
        recall = covered[ref_id] / ref_sizes[ref_id]
        lesions.append({**lesion, "coverage": float(recall), "detected": bool(covered[ref_id]),
                        "covered_50pct": bool(recall >= .5)})
    components, n = ndimage.label(scoped, structure=np.ones((3, 3, 3), bool))
    touched = np.unique(components[masks.target])
    fp_components = n - int(np.count_nonzero(touched))
    score.update(n_target_lesions=len(lesions), detected_lesions=sum(x["detected"] for x in lesions),
                 covered_lesions=sum(x["covered_50pct"] for x in lesions), fp_lesions=fp_components,
                 fp_volume_ml=score.pop("fp_volume") / 1000.,
                 subgroup="qualifying_tumor" if lesions else
                 "small_tumor_only" if masks.ignore.any() else "tumor_free")
    return score, lesions


def save_overlay(hu, target, baseline, hybrid, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, mask, title in zip(axes, (target, baseline, hybrid), ("Reference >=10 mm", "Baseline", "GLCM additions")):
        ax.imshow(hu.T, cmap="gray", vmin=-45, vmax=105, origin="lower")
        if mask.any() and not mask.all():
            ax.contour(mask.T, levels=[.5], colors=["red"], linewidths=.7, origin="lower")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate_volume(case, data_dir, bundle, output_dir):
    """Run every liver slice, save canonical RAS masks and paired metrics."""
    start = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = load_segmentation(case, data_dir)
    shape, spacing = case_geometry(case, data_dir)
    masks = gc.lesion_masks(labels, spacing)
    baseline = np.zeros(shape, bool)
    hybrid = np.zeros(shape, bool)
    zs = np.flatnonzero((labels > 0).any(axis=(0, 1)))
    overlay_z = int(np.argmax(masks.target.sum(axis=(0, 1)))) if masks.target.any() else int(zs[len(zs)//2]) if len(zs) else 0
    for z, hu, seg, slice_spacing in iter_case_slices(case, zs.tolist(), data_dir):
        result = gc.predict_hybrid(hu, seg > 0, slice_spacing, bundle)
        baseline[:, :, z], hybrid[:, :, z] = result["baseline"], result["mask"]
        if z == overlay_z:
            save_overlay(hu, masks.target[:, :, z], result["baseline"], result["mask"], output_dir / "overlay.png")
    if np.any(baseline & ~hybrid):
        raise AssertionError("Baseline pixels were removed")
    if np.any((hybrid & ~baseline) & (labels == 0)):
        raise AssertionError("Additions outside supplied liver")
    rows, lesion_rows = [], []
    for method, prediction in (("baseline", baseline), ("hybrid", hybrid)):
        score, lesions = volume_scores(prediction, labels, spacing, masks)
        rows.append({"case_id": case, "method": method, **score})
        lesion_rows.extend({"case_id": case, "method": method, **l} for l in lesions)
    np.savez_compressed(output_dir / "masks.npz", baseline=baseline, hybrid=hybrid,
                        spacing=np.array(spacing), axes="canonical RAS X,Y,Z")
    # NIfTI files preserve the canonical reference geometry for downstream viewers.
    import nibabel as nib
    from psib.core.data_io import _pairs
    reference = nib.as_closest_canonical(nib.load(str(_pairs(data_dir)[case][1])))
    for name, mask in (("baseline", baseline), ("hybrid", hybrid)):
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), reference.affine), output_dir / f"{name}.nii.gz")
    pd.DataFrame(rows).to_csv(output_dir / "metrics.csv", index=False)
    pd.DataFrame(lesion_rows, columns=["case_id", "method", "component_id", "voxel_count", "volume_cm3",
                  "max_axial_feret_mm", "bbox_start_z", "extent_z_mm", "eligible", "coverage", "detected",
                  "covered_50pct"]).to_csv(output_dir / "lesions.csv", index=False)
    return {"case_id": case, "seconds": time.perf_counter()-start, "liver_slices": len(zs),
            "baseline_preserved": True, "bundle_sha256": gc.bundle_hash(bundle)}


def paired_summary(frame, seed=2026):
    """Patient-weighted outcomes and paired bootstrap intervals; no model selection."""
    base = frame[frame.method == "baseline"].set_index("case_id").sort_index()
    hybrid = frame[frame.method == "hybrid"].set_index("case_id").sort_index()
    if not base.index.equals(hybrid.index) or base.empty or base.index.has_duplicates:
        raise ValueError("Expected one baseline/hybrid pair per patient")
    rng = np.random.default_rng(seed)
    result = {"patients": len(base), "metrics": {}, "uncertainty": "paired patient bootstrap, 2000 replicates"}
    for metric in ("dice", "recall", "fp_volume_ml", "fp_lesions"):
        b, h = base[metric].to_numpy(float), hybrid[metric].to_numpy(float)
        valid = np.isfinite(b) & np.isfinite(h)
        delta = h[valid]-b[valid]
        interval = None
        if len(delta) >= 2:
            boot = delta[rng.integers(0, len(delta), size=(2000, len(delta)))].mean(axis=1)
            interval = np.quantile(boot, [.025, .975]).tolist()
        result["metrics"][metric] = {"n": int(valid.sum()),
            "baseline_mean": float(b[valid].mean()) if valid.any() else None,
            "hybrid_mean": float(h[valid].mean()) if valid.any() else None,
            "mean_delta": float(delta.mean()) if len(delta) else None, "delta_95pct_interval": interval}
    result["observed_success"] = all(result["metrics"][m]["mean_delta"] is not None and
                                      result["metrics"][m]["mean_delta"] > 0 for m in ("dice", "recall"))
    result["recommendation"] = "candidate improved observed metrics" if result["observed_success"] else "retain baseline"
    result["subgroups"] = {}
    for group, rows in frame.groupby("subgroup"):
        result["subgroups"][group] = {method: {"patients": len(g), "mean_dice": float(g.dice.mean()),
            "mean_fp_volume_ml": float(g.fp_volume_ml.mean())} for method, g in rows.groupby("method")}
    return result


def write_report(output_dir, case_ids, provenance):
    output_dir = Path(output_dir)
    frame = pd.concat([pd.read_csv(output_dir / f"case_{c:03d}" / "metrics.csv") for c in case_ids], ignore_index=True)
    lesions = pd.concat([pd.read_csv(output_dir / f"case_{c:03d}" / "lesions.csv") for c in case_ids], ignore_index=True)
    frame.to_csv(output_dir / "metrics_per_patient.csv", index=False)
    lesions.to_csv(output_dir / "lesions.csv", index=False)
    summary = {**paired_summary(frame), **provenance}
    bins = []
    for method in ("baseline", "hybrid"):
        for name, lo, hi in (("10-20 mm", 10, 20), (">=20 mm", 20, np.inf)):
            subset = lesions[(lesions.method == method) & (lesions.max_axial_feret_mm >= lo) &
                             (lesions.max_axial_feret_mm < hi)]
            bins.append({"method": method, "size_group": name, "lesions": len(subset),
                         "detected": int(subset.detected.sum()), "covered_50pct": int(subset.covered_50pct.sum()),
                         "mean_coverage": float(subset.coverage.mean()) if len(subset) else None})
    summary["lesion_size_groups"] = bins
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# GLCM full-volume evaluation", "", f"Evaluation: {provenance['evaluation_kind']}",
             f"Patients: {summary['patients']}", "", "| Metric | Baseline | Hybrid | Change |",
             "| --- | ---: | ---: | ---: |"]
    for metric, values in summary["metrics"].items():
        fmt = lambda x: "N/A" if x is None else f"{x:.5f}"
        lines.append(f"| {metric} | {fmt(values['baseline_mean'])} | {fmt(values['hybrid_mean'])} | {fmt(values['mean_delta'])} |")
    lines += ["", f"Observed success criterion met: {summary['observed_success']}.",
              "Both coverage and mean per-patient Dice must increase. Confidence intervals and subgroup results are in summary.json.",
              "Reference lesions <10 mm are ignored for scoring; predictions on healthy tissue remain false positives.",
              "Baseline pixels are preserved; no prediction-time diameter filter is applied.",
              "Local development results have been used for tuning and are not an independent final test."]
    (output_dir / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return summary
