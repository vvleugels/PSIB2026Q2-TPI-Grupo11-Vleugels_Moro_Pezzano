#!/usr/bin/env python3
"""Evaluate a selected fold checkpoint only on its excluded outer patients."""
import argparse
import json
from pathlib import Path
import time
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from run_patient_fold import load_cases,make_model,probability,validate_fold,atomic_json,source_identity
from psib.learning.data import file_hash
from psib.learning.lesion_metrics import evaluate_lesions
from psib.core.data_io import _pairs,load_segmentation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--folds',required=True)
    p.add_argument('--data-dir',default='data/fullDB');p.add_argument('--cache-root',required=True)
    p.add_argument('--output',required=True);p.add_argument('--device',default='cpu')
    p.add_argument('--threads',type=int,default=6);p.add_argument('--resume',action='store_true')
    args=p.parse_args();torch.set_num_threads(args.threads)
    cp=torch.load(args.checkpoint,map_location='cpu',weights_only=False);config=cp['config']
    if config['benchmark'] or 'threshold' not in cp:
        raise ValueError('Evaluation requires a validation-selected checkpoint, not a pilot or unselected last checkpoint')
    if file_hash(args.folds)!=config['folds_sha256']:
        raise ValueError('Fold manifest differs from training')
    cohort=json.loads(Path(args.folds).read_text());records={r['case_id']:r for r in cohort['patients']}
    split=next(f for f in cohort['folds'] if f['fold']==config['fold'])
    if split!=config['split']:
        raise ValueError('Checkpoint patient split differs from manifest')
    validate_fold(split,records)
    _,code_hash=source_identity()
    manifest=dict(checkpoint_sha256=file_hash(args.checkpoint),folds_sha256=file_hash(args.folds),
        evaluation_code_sha256=code_hash,evaluator_sha256=file_hash(__file__),fold=config['fold'],recipe=config['recipe'],
        threshold=cp['threshold'],ids=split['evaluation_ids'],evidence='excluded-patient internal development evaluation')
    out=Path(args.output)
    if args.resume:
        if json.loads((out/'manifest.json').read_text())!=manifest:
            raise ValueError('Evaluation resume provenance changed')
    else:
        out.mkdir(parents=True,exist_ok=False);atomic_json(out/'manifest.json',manifest)
    model=make_model(config).to(args.device);model.load_state_dict(cp['state_dict'])
    patients=[];lesions=[];pairs=_pairs(args.data_dir)
    for cid in split['evaluation_ids']:
        folder=out/f'case_{cid:03d}';receipt_path=folder/'receipt.json'
        if not receipt_path.exists():
            started=time.monotonic();case=load_cases([cid],records,args,config)[cid]
            prob=probability(model,case,config,args.device)
            labels=load_segmentation(cid,args.data_dir)
            mask=(prob>=cp['threshold'])&(labels>0)
            summary,rows=evaluate_lesions(mask,labels,case.meta['spacing'])
            folder.mkdir(exist_ok=True)
            image=nib.as_closest_canonical(nib.load(str(pairs[cid][1])))
            nib.save(nib.Nifti1Image(mask.astype(np.uint8),image.affine),folder/'prediction.nii.gz')
            patient=dict(case_id=cid,fold=config['fold'],recipe=config['recipe'],seconds=time.monotonic()-started,**summary)
            rows=[dict(case_id=cid,fold=config['fold'],recipe=config['recipe'],coverage_at_least_half=r['coverage']>=.5,**r) for r in rows]
            atomic_json(folder/'metrics.json',patient);atomic_json(folder/'lesions.json',rows)
            atomic_json(receipt_path,dict(manifest=manifest,source_hashes=[file_hash(p) for p in pairs[cid]],
                artifacts={name:file_hash(folder/name) for name in ('prediction.nii.gz','metrics.json','lesions.json')}))
            del prob,mask,labels,case
        receipt=json.loads(receipt_path.read_text())
        if receipt['manifest']!=manifest or receipt['source_hashes']!=[file_hash(p) for p in pairs[cid]]:
            raise ValueError('Completed case provenance changed')
        if any(file_hash(folder/name)!=digest for name,digest in receipt['artifacts'].items()):
            raise ValueError('Completed case artifact changed')
        patients.append(json.loads((folder/'metrics.json').read_text()))
        lesions.extend(json.loads((folder/'lesions.json').read_text()))
        print(f'Evaluated excluded patient {cid}',flush=True)
    pd.DataFrame(patients).to_csv(out/'per_patient.csv',index=False)
    pd.DataFrame(lesions).to_csv(out/'per_lesion.csv',index=False)
    atomic_json(out/'completed.json',dict(patients=len(patients),lesions=len(lesions),manifest=manifest))


if __name__=='__main__':
    main()
