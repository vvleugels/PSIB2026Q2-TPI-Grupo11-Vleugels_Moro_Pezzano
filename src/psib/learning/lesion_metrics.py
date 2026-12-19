"""Reference-lesion Dice stratified by physical size, including missed lesions.

Each reference lesion is compared to the union of ALL complete predicted 3D
components that overlap it. Excess predicted tissue is penalized. If a prediction
merges multiple reference lesions it participates in each lesion comparison
(and is flagged); per-lesion scores must not be pooled as voxel counts.
Unmatched predictions are reported separately and included in full-volume Dice.
"""
import numpy as np
from scipy import ndimage as ndi
from psib.core.morphology3d import tumor_components_3d
from psib.explore.glcm_classifier import scoped_scores

BINS = ('<10 mm', '10–<20 mm', '≥20 mm')


def size_bin(diameter):
    return BINS[0] if diameter < 10 else BINS[1] if diameter < 20 else BINS[2]


def evaluate_lesions(prediction, labels, spacing):
    prediction = np.asarray(prediction, dtype=bool)
    labels = np.asarray(labels)
    if prediction.shape != labels.shape or prediction.ndim != 3:
        raise ValueError('Prediction and reference must be aligned 3D volumes')
    records, data = tumor_components_3d(labels, spacing, connectivity=26)
    components, count = ndi.label(prediction, structure=np.ones((3, 3, 3), bool))
    sizes = np.bincount(components.ravel(), minlength=count+1)
    matched = set()
    rows = []
    associations = {}
    eligible = np.zeros(labels.shape, dtype=bool)
    ignore = np.zeros(labels.shape, dtype=bool)
    if data is not None:
        references, bounds, objects = data
        crop = tuple(slice(a, b) for a, b in bounds)
        predicted_crop = components[crop]
        eligible[crop] = np.isin(references, [r['component_id'] for r in records if r['max_axial_feret_mm'] >= 10])
        ignore[crop] = (references > 0) & ~eligible[crop]
        for record in records:
            rid = record['component_id']
            obj = objects[rid-1]
            ids, overlaps = np.unique(predicted_crop[obj][references[obj] == rid], return_counts=True)
            nonzero = ids > 0
            ids, overlaps = ids[nonzero], overlaps[nonzero]
            tp = int(overlaps.sum())
            predicted = int(sizes[ids].sum())
            reference = record['voxel_count']
            matched.update(map(int, ids))
            for pid in ids:
                associations.setdefault(int(pid), []).append(rid)
            rows.append(dict(component_id=rid, diameter_mm=record['max_axial_feret_mm'],
                size_group=size_bin(record['max_axial_feret_mm']), reference_voxels=reference,
                matched_prediction_voxels=predicted, intersection_voxels=tp,
                dice=2*tp/(predicted+reference), coverage=tp/reference,
                detected=bool(tp), predicted_component_ids=list(map(int, ids))))
    for row in rows:
        row['shared_prediction'] = any(len(associations[p]) > 1 for p in row['predicted_component_ids'])
    voxel_ml = float(np.prod(spacing))/1000
    all_score = scoped_scores(prediction, labels == 2, np.zeros_like(prediction), float(np.prod(spacing)))
    scoped = scoped_scores(prediction, eligible, ignore, float(np.prod(spacing)))
    unmatched = [p for p in range(1, count+1) if p not in matched]
    summary = dict(dice_all_tumors=all_score['dice'],
        coverage_all_tumors=all_score['recall'] if all_score['reference'] else None,
        dice_ge10mm=scoped['dice'], coverage_ge10mm=scoped['recall'] if scoped['reference'] else None,
        reference_voxels=all_score['reference'], predicted_voxels=all_score['predicted'],
        tp_voxels=all_score['tp'], fp_voxels=all_score['fp'], fp_volume_ml=all_score['fp']*voxel_ml,
        lesions=len(rows), missed_lesions=sum(not row['detected'] for row in rows),
        unmatched_prediction_components=len(unmatched),
        unmatched_prediction_volume_ml=float(sizes[unmatched].sum())*voxel_ml,
        shared_prediction_components=sum(len(ids)>1 for ids in associations.values()))
    return summary, rows
