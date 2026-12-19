#!/usr/bin/env python3
"""Run the frozen committed U-Net on every paired case and report lesion-size Dice."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import time
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from train_tumor_net import predict, identity
from psib.learning.inference import checkpoint_inference
from psib.learning.data import Case, prepare_case, native_probability, file_hash
from psib.learning.unet import UNet
from psib.learning.lesion_metrics import evaluate_lesions, BINS
from psib.core.data_io import _pairs, load_segmentation


def atomic_json(path, value):
    path=Path(path); temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def signatures(pair):
    return [dict(path=str(p.resolve()), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in pair]


def one_case(case_id, data_dir, checkpoint_path, output, threads, reuse_cache_root=None):
    torch.set_num_threads(threads)
    start=time.monotonic(); output=Path(output); folder=output/f'case_{case_id:03d}'
    folder.mkdir(exist_ok=True)
    pair=_pairs(data_dir)[case_id]
    sources=[dict(path=str(p.resolve()),sha256=file_hash(p)) for p in pair]
    checkpoint=torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    training=set(checkpoint['training_ids']); validation=set(checkpoint['validation_ids'])
    train_hashes={r[0]['sha256'] for c,r in checkpoint['sources'].items() if int(c) in training}
    val_hashes={r[0]['sha256'] for c,r in checkpoint['sources'].items() if int(c) in validation}
    cohort='training' if case_id in training or sources[0]['sha256'] in train_hashes else 'validation' if case_id in validation or sources[0]['sha256'] in val_hashes else 'new_to_model'
    cache=folder/'cache'
    if reuse_cache_root:
        previous=Path(reuse_cache_root)/f'case_{case_id:03d}'
        receipt=json.loads((previous/'receipt.json').read_text())
        if [r['sha256'] for r in sources] != [r['sha256'] for r in receipt['sources']]:
            raise ValueError('Reused cache source CT/labels differ')
        cache=previous/'cache'
        meta=json.loads((cache/'meta.json').read_text())
        if meta['spacing_xy'] != checkpoint['spacing_xy']:
            raise ValueError('Reused cache spacing differs')
    else:
        meta=prepare_case(case_id,data_dir,cache,checkpoint['spacing_xy'])
    case=Case(cache); model=UNet(checkpoint['width']); model.load_state_dict(checkpoint['state_dict'])
    probability=native_probability(predict(model,case,'cpu',inference=checkpoint_inference(checkpoint)),meta)
    labels=load_segmentation(case_id,data_dir)
    prediction=(probability>=checkpoint['threshold']) & (labels>0)
    del probability, model, case
    reference=nib.as_closest_canonical(nib.load(str(pair[1])))
    nib.save(nib.Nifti1Image(prediction.astype(np.uint8),reference.affine),folder/'prediction.nii.gz')
    score,lesions=evaluate_lesions(prediction,labels,meta['spacing'])
    summary=dict(case_id=case_id,cohort=cohort,seconds=time.monotonic()-start,**score)
    atomic_json(folder/'lesions.json',[dict(case_id=case_id,cohort=cohort,**row) for row in lesions])
    atomic_json(folder/'metrics.json',summary)
    atomic_json(folder/'receipt.json',dict(case_id=case_id,sources=sources,summary=summary))
    return summary


def report(output, ids):
    model_info=json.loads((output/'manifest.json').read_text())['model']
    patient_rows=[]; lesion_rows=[]
    for c in ids:
        folder=output/f'case_{c:03d}'
        patient_rows.append(json.loads((folder/'metrics.json').read_text()))
        lesion_rows.extend(json.loads((folder/'lesions.json').read_text()))
    patients=pd.DataFrame(patient_rows)
    lesions=pd.DataFrame(lesion_rows,columns=['case_id','cohort','component_id','diameter_mm','size_group',
        'reference_voxels','matched_prediction_voxels','intersection_voxels','dice','coverage','detected',
        'predicted_component_ids','shared_prediction'])
    patients.to_csv(output/'per_patient.csv',index=False)
    lesions.to_csv(output/'per_lesion.csv',index=False)
    groups=[]; cohort_rows=[]
    for cohort in ('all','training','validation','new_to_model'):
        p=patients if cohort=='all' else patients[patients.cohort==cohort]
        sub=lesions if cohort=='all' else lesions[lesions.cohort==cohort]
        cohort_rows.append(dict(cohort=cohort,patients=len(p),mean_patient_dice_all=p.dice_all_tumors.mean(),
            mean_patient_dice_ge10mm=p.dice_ge10mm.mean(),mean_coverage_all=p.coverage_all_tumors.mean(),
            mean_fp_volume_ml=p.fp_volume_ml.mean(),unmatched_components=int(p.unmatched_prediction_components.sum())))
        for group in BINS:
            g=sub[sub.size_group==group]
            groups.append(dict(cohort=cohort,size_group=group,patients=g.case_id.nunique(),lesions=len(g),
                mean_lesion_dice=g.dice.mean(),median_lesion_dice=g.dice.median(),
                mean_patient_lesion_dice=g.groupby('case_id').dice.mean().mean() if len(g) else np.nan,
                detected=int(g.detected.sum()),missed=int((~g.detected.astype(bool)).sum()),
                mean_coverage=g.coverage.mean(),shared_prediction_lesions=int(g.shared_prediction.sum())))
    table=pd.DataFrame(groups);table.to_csv(output/'dice_by_size.csv',index=False)
    pd.DataFrame(cohort_rows).to_csv(output/'cohorts.csv',index=False)
    lines=['# Evaluación del U-Net congelado por tamaño de lesión','',f'Pacientes completados: {len(patients)}.',
        '', f"Modelo: época {model_info['epoch']}, umbral fijo {model_info['threshold']:.2f}. Sin reentrenamiento ni ajuste de umbral durante esta evaluación.",
        'Diámetro: máximo Feret axial entre centros de vóxeles, lesiones 3D con conectividad 26.',
        'Se incluyen los tumores <10 mm aunque fueron ignorados durante el entrenamiento.',
        '', 'Dice por lesión: referencia frente a la unión de componentes predichos completos que la intersectan.',
        'Una lesión omitida puntúa 0. Las predicciones que unen varias lesiones penalizan cada comparación y se identifican en el CSV.',
        'Los falsos positivos sin contacto con tumores no tienen tamaño de referencia: se informan aparte y sí penalizan el Dice global por paciente.',
        'El promedio por lesión no equivale al Dice global por paciente. Los pacientes sin lesiones de un rango no se cuentan en ese rango.', '']
    for cohort,title in [('all','Todos los casos'),('new_to_model','Casos no usados para ajustar el U-Net')]:
        lines.extend([f'## {title}', '', '| Tamaño | Pacientes | Lesiones | Dice medio por lesión | Mediana | No detectadas |',
                      '| --- | ---: | ---: | ---: | ---: | ---: |'])
        for row in groups:
            if row['cohort']==cohort:
                val=lambda x: 'N/A' if not np.isfinite(x) else f'{x:.4f}'
                lines.append(f"| {row['size_group']} | {row['patients']} | {row['lesions']} | {val(row['mean_lesion_dice'])} | {val(row['median_lesion_dice'])} | {row['missed']} |")
        lines.append('')
    lines+=['## Dice global de volumen completo', '', '| Cohorte | Pacientes | Dice todos los tumores | Dice referencias ≥10 mm | FP medios (ml) |',
            '| --- | ---: | ---: | ---: | ---: |']
    for row in cohort_rows:
        lines.append(f"| {row['cohort']} | {row['patients']} | {row['mean_patient_dice_all']:.4f} | {row['mean_patient_dice_ge10mm']:.4f} | {row['mean_fp_volume_ml']:.2f} |")
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    return table


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--workers',type=int,default=3);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--cases',nargs='+',type=int)
    p.add_argument('--reuse-cache-root',help='Reuse verified preprocessing from an earlier evaluate_tumor_sizes run')
    args=p.parse_args();output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    pairs=_pairs(args.data_dir);ids=sorted(pairs) if args.cases is None else sorted(args.cases)
    if not ids or len(ids)!=len(set(ids)) or not set(ids)<=set(pairs):
        raise ValueError('Expected unique available case IDs')
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if args.reuse_cache_root:
        previous=json.loads((Path(args.reuse_cache_root)/'manifest.json').read_text())
        if previous['model_code_sha256'] != identity():
            raise ValueError('Preprocessing/model code differs from the cache-producing run')
    manifest=dict(checkpoint_sha256=file_hash(args.checkpoint),data_dir=str(Path(args.data_dir).resolve()),
        model={key:checkpoint[key] for key in ('epoch','threshold','training_ids','validation_ids')},
        reuse_cache_root=str(Path(args.reuse_cache_root).resolve()) if args.reuse_cache_root else None,
        case_ids=ids,sources={str(c):signatures(pairs[c]) for c in ids},model_code_sha256=identity(),
        evaluator_sha256=file_hash(__file__),metrics_sha256=file_hash(Path(__file__).resolve().parents[2]/'src/psib/learning/lesion_metrics.py'),
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    manifest_path=output/'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())!=manifest:
            raise ValueError('Run inputs or evaluator changed; use a new output directory')
    else:
        atomic_json(manifest_path,manifest)
    pending=[c for c in ids if not (output/f'case_{c:03d}'/'receipt.json').exists()]
    errors=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
        futures={pool.submit(one_case,c,args.data_dir,args.checkpoint,str(output),args.threads,args.reuse_cache_root):c for c in pending}
        for future in as_completed(futures):
            c=futures[future]
            try:
                row=future.result()
                print(f"Case {c}: {row['cohort']}, Dice all={row['dice_all_tumors']:.4f}, lesions={row['lesions']}, {row['seconds']:.1f}s",flush=True)
            except Exception as exc:
                errors.append(dict(case_id=c,error=repr(exc)))
                print(f'ERROR case {c}: {exc!r}',flush=True)
    atomic_json(output/'errors.json',errors)
    if errors:
        raise RuntimeError(f'{len(errors)} cases failed; inspect errors.json and resume without changing inputs')
    current={str(c):signatures(pairs[c]) for c in ids}
    if current!=manifest['sources']:
        raise ValueError('Source files changed while evaluating')
    table=report(output,ids)
    print(table.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
