#!/usr/bin/env python3
"""Paired patient-level reporting for complete fixed-fold evaluations."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run_patient_fold import atomic_json
from psib.learning.data import file_hash


def paired_interval(before,after,seed=2026,draws=5000):
    difference=np.asarray(after,dtype=float)-np.asarray(before,dtype=float)
    difference=difference[np.isfinite(difference)]
    if not len(difference):return dict(n=0,mean=None,low=None,high=None)
    rng=np.random.default_rng(seed)
    means=np.mean(rng.choice(difference,size=(draws,len(difference)),replace=True),axis=1)
    low,high=np.quantile(means,[.025,.975])
    return dict(n=len(difference),mean=float(difference.mean()),low=float(low),high=float(high))


def collect(root,cohort,folds_hash,recipe):
    source_records={r["case_id"]:r for r in cohort["patients"]}
    patients=[];lesions=[]
    for fold in cohort['folds']:
        folder=Path(root)/f'fold_{fold["fold"]}'
        completed=json.loads((folder/'completed.json').read_text());manifest=completed['manifest']
        if manifest['folds_sha256']!=folds_hash or manifest['recipe']!=recipe:
            raise ValueError('Evaluation cohort identity or model recipe differs')
        if set(manifest['ids'])!=set(fold['evaluation_ids']) or manifest['fold']!=fold['fold']:
            raise ValueError('Evaluation does not match expected outer fold')
        for cid in manifest['ids']:
            case=folder/f'case_{cid:03d}';receipt=json.loads((case/'receipt.json').read_text())
            expected=source_records[cid]
            if receipt['source_hashes']!=[expected['ct_sha256'],expected['label_sha256']]:
                raise ValueError('Case source identity differs from fixed cohort')
            if receipt['manifest']!=manifest:
                raise ValueError('Case evaluation provenance differs')
            for name,digest in receipt['artifacts'].items():
                if file_hash(case/name)!=digest:raise ValueError('Changed evaluation artifact')
            patient=json.loads((case/'metrics.json').read_text())
            if patient['case_id']!=cid or patient['fold']!=fold['fold'] or patient['recipe']!=recipe:
                raise ValueError('Patient result identity differs from evaluation')
            patients.append(patient)
            lesions.extend(json.loads((case/'lesions.json').read_text()))
    frame=pd.DataFrame(patients)
    expected={r['case_id'] for r in cohort['patients']}
    if frame.case_id.duplicated().any() or set(frame.case_id)!=expected:
        raise ValueError('Each patient must have exactly one excluded prediction per recipe')
    return frame.sort_values('case_id').set_index('case_id'),pd.DataFrame(lesions)


def summarize(patients,lesions):
    positive=patients.reference_voxels>0
    sizes=[]
    for label in ('<10 mm','10–<20 mm','≥20 mm'):
        group=lesions[lesions.size_group==label]
        sizes.append(dict(size_group=label,n=len(group),dice=float(group.dice.mean()) if len(group) else None,
            coverage=float(group.coverage.mean()) if len(group) else None,
            missed=int((~group.detected).sum()),coverage_at_least_half=int((group.coverage>=.5).sum())))
    return dict(patients=len(patients),mean_dice_ge10=float(patients.dice_ge10mm.mean()),
        mean_dice_all=float(patients.dice_all_tumors.mean()),mean_coverage_ge10=float(patients.coverage_ge10mm.mean()),
        positive_patient_dice=float(patients.loc[positive,'dice_all_tumors'].mean()),
        tumor_free_patients=int((~positive).sum()),tumor_free_dice=float(patients.loc[~positive,'dice_all_tumors'].mean()) if (~positive).any() else None,
        fp_median_ml=float(patients.fp_volume_ml.median()),fp_p95_ml=float(patients.fp_volume_ml.quantile(.95)),
        worst_fp=patients.nlargest(5,'fp_volume_ml')[['fp_volume_ml','dice_all_tumors']].reset_index().to_dict('records'),
        sizes=sizes,fold_dice=patients.groupby('fold').dice_ge10mm.mean().to_dict())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folds',required=True);p.add_argument('--baseline',required=True)
    p.add_argument('--corrected',required=True);p.add_argument('--volumetric',required=True)
    p.add_argument('--output',required=True);args=p.parse_args()
    cohort=json.loads(Path(args.folds).read_text());out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    frames={};summary={};all_lesions=[]
    for name in ('baseline','corrected','volumetric'):
        patients,lesions=collect(getattr(args,name),cohort,file_hash(args.folds),'3d' if name=='volumetric' else name)
        frames[name]=patients;summary[name]=summarize(patients,lesions)
        patients.to_csv(out/f'{name}_patients.csv');lesions.to_csv(out/f'{name}_lesions.csv',index=False)
        pd.DataFrame(summary[name]['sizes']).to_csv(out/f'{name}_size_table.csv',index=False)
    comparisons={}
    for name in ('corrected','volumetric'):
        comparisons[name]={metric:paired_interval(frames['baseline'][metric],frames[name][metric])
            for metric in ('dice_ge10mm','dice_all_tumors','coverage_ge10mm','fp_volume_ml')}
    report=dict(evidence='internal development, not an independent external test',summary=summary,paired_changes=comparisons,
        target=.65,achieved={name:summary[name]['mean_dice_ge10']>=.65 for name in summary},
        uncertainty='Patient bootstrap describes paired variation; overlapping training sets and prior cohort use limit inference')
    atomic_json(out/'comparison.json',report)
    lines=['# Five-fold tumor segmentation comparison','',report['evidence'],'',
        '| Model | Dice ≥10 mm | All-lesion Dice | Coverage ≥10 mm | FP median / p95 (ml) |',
        '| --- | ---: | ---: | ---: | ---: |']
    for name,s in summary.items():
        lines.append(f'| {name} | {s["mean_dice_ge10"]:.4f} | {s["mean_dice_all"]:.4f} | {s["mean_coverage_ge10"]:.4f} | {s["fp_median_ml"]:.2f} / {s["fp_p95_ml"]:.2f} |')
    lines+=['',report['uncertainty'],'','Missed lesions contribute zero Dice in all size tables. See CSVs for per-patient and per-lesion results.']
    (out/'comparison.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
