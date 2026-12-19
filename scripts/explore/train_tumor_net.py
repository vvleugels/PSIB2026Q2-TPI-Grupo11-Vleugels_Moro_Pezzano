#!/usr/bin/env python3
"""Prepare, train from scratch, and evaluate a compact patient-separated U-Net."""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from psib.learning.data import Case, source_records, prepare_case, sample_patch, native_probability, file_hash
from psib.learning.unet import UNet, masked_loss
from psib.learning.inference import predict_patches, checkpoint_inference
from psib.learning.selection import THRESHOLDS, select_threshold
from psib.learning.sampling import BalancedSampler, attach_native_components
from psib.core.data_io import load_segmentation, case_geometry, _pairs
from psib.explore.glcm_classifier import lesion_masks, scoped_scores


def identity():
    paths=[Path(__file__),Path(__file__).resolve().parents[2]/'src/psib/learning/data.py',
           Path(__file__).resolve().parents[2]/'src/psib/learning/unet.py',
           Path(__file__).resolve().parents[2]/'src/psib/learning/inference.py',
           Path(__file__).resolve().parents[2]/'src/psib/learning/selection.py',
           Path(__file__).resolve().parents[2]/'src/psib/learning/sampling.py']
    return hashlib.sha256(''.join(file_hash(p) for p in paths).encode()).hexdigest()


def checked_manifest(cache):
    """Refuse stale caches after source CTs/labels have been replaced or edited."""
    manifest=json.loads((Path(cache)/'manifest.json').read_text())
    if manifest.get('schema')!=1:
        raise ValueError('Unsupported preprocessing manifest schema')
    for records in manifest['sources'].values():
        for record in records:
            if file_hash(record['path'])!=record['sha256']:
                raise ValueError('Source changed since preprocessing; create a fresh cache')
    return manifest


def prepare(args):
    output=Path(args.cache)
    if (output/'manifest.json').exists():
        raise ValueError('Cache already exists; use a new directory to avoid mixing datasets')
    sources=source_records(args.data_dir)
    if not sources:
        raise ValueError('No paired CT and masks found')
    hashes=[r[0]['sha256'] for r in sources.values()]
    if len(hashes)!=len(set(hashes)):
        raise ValueError('Duplicate CT files under different patient IDs')
    output.mkdir(parents=True,exist_ok=True)
    records=[]
    for case in map(int,sources):
        records.append(prepare_case(case,args.data_dir,output/f'case_{case:03d}',args.spacing))
        print(f'Prepared {case}: {records[-1]["eligible_lesions"]} eligible lesions',flush=True)
    manifest=dict(schema=1,data_dir=str(Path(args.data_dir).resolve()),sources=sources,
                  cases=records,code_sha256=identity(),spacing_xy=args.spacing)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))


def validate_split(train, val, available):
    if not train or not val or len(set(train))!=len(train) or len(set(val))!=len(val):
        raise ValueError('Nonempty, unique training and validation patient IDs are required')
    if set(train)&set(val):
        raise ValueError('Training and validation patients overlap')
    if not (set(train)|set(val))<=set(available):
        raise ValueError('Requested patients missing from cache')


@torch.no_grad()
def predict(model,case,device,batch=4,inference=None):
    inference=inference or {'mode':'whole'}
    if inference['mode']=='patch':
        return predict_patches(model,case,device,size=inference['size'],batch=batch,overlap=inference.get('overlap',.5))
    if inference['mode']!='whole':
        raise ValueError('Unknown inference mode')
    model.eval()
    result=np.zeros(case.ct.shape,dtype=np.float32)
    zs=case.liver_z
    for start in range(0,len(zs),batch):
        indices=zs[start:start+batch]
        x=torch.from_numpy(np.stack([case.channels(int(z)) for z in indices])).to(device)
        h,w=x.shape[-2:]
        x=F.pad(x,(0,(-w)%8,0,(-h)%8))
        prob=model(x).sigmoid()[:,:h,:w].cpu().numpy()
        result[indices]=prob
    return result


def score_cases(model, cases, manifest, device, thresholds, output=None, inference=None):
    rows=[]
    for cid,case in cases.items():
        prob=native_probability(predict(model,case,device,inference=inference),case.meta)
        labels=load_segmentation(cid,manifest['data_dir'])
        scope=lesion_masks(labels,case.meta['spacing'])
        for threshold in thresholds:
            mask=(prob>=threshold)&(labels>0)
            score=scoped_scores(mask,scope.target,scope.ignore,float(np.prod(case.meta['spacing'])))
            rows.append(dict(case_id=cid,threshold=threshold,**score))
        if output is not None:
            import nibabel as nib
            reference=nib.as_closest_canonical(nib.load(str(_pairs(manifest['data_dir'])[cid][1])))
            mask=(prob>=thresholds[0])&(labels>0)
            nib.save(nib.Nifti1Image(mask.astype(np.uint8),reference.affine),str(output/f'case_{cid:03d}.nii.gz'))
        print(f'Evaluated {cid}',flush=True)
    return pd.DataFrame(rows)


def train(args):
    out=Path(args.output)
    if out.exists():
        raise ValueError('Training output exists; use a new run directory')
    manifest=checked_manifest(args.cache)
    validate_split(args.train,args.val,[int(c) for c in manifest['sources']])
    if args.epochs<1 or args.steps<1 or args.batch<1 or args.patch<16 or args.patch%8 or args.validate_every<1 or args.lr<=0:
        raise ValueError('Positive epochs/steps/batch and patch >=16 divisible by 8 required')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    train_cases={c:Case(Path(args.cache)/f'case_{c:03d}') for c in args.train}
    val_cases={c:Case(Path(args.cache)/f'case_{c:03d}') for c in args.val}
    if not any(len(c.positive_z) for c in train_cases.values()):
        raise ValueError('No eligible training lesions')
    sampler=None
    if args.sampling=='balanced':
        if not args.fold_manifest:
            raise ValueError('Balanced sampling requires the verified patient manifest')
        cohort=json.loads(Path(args.fold_manifest).read_text())
        records={r['case_id']:r for r in cohort['patients']}
        for cid,case in train_cases.items():
            record=records[cid]
            if [r['sha256'] for r in manifest['sources'][str(cid)]] != [record['ct_sha256'],record['label_sha256']]:
                raise ValueError('Sampling manifest source identity mismatch')
            attach_native_components(case,load_segmentation(cid,manifest['data_dir']),record['lesions'])
        sampler=BalancedSampler(train_cases)
    model=UNet(args.width).to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    out.mkdir(parents=True)
    config={**vars(args), 'initialization':'random; no pretrained weights',
            'data_dir':manifest['data_dir'],
            'code_sha256':identity(),'manifest_sha256':file_hash(Path(args.cache)/'manifest.json'),
            'torch_version':str(torch.__version__),'parameters':sum(p.numel() for p in model.parameters())}
    (out/'run.json').write_text(json.dumps(config,indent=2))
    inference=dict(mode=args.inference,size=args.patch,overlap=.5)
    best=-1.; history=[]; t=time.monotonic()
    for epoch in range(1,args.epochs+1):
        model.train(); losses=[]
        for _ in range(args.steps):
            patches=[sampler.patch2d(rng,args.patch) if sampler else sample_patch(train_cases[int(rng.choice(args.train))],rng,args.patch) for _ in range(args.batch)]
            x,y,valid=[torch.from_numpy(np.stack(v)).to(args.device) for v in zip(*patches)]
            optimizer.zero_grad(set_to_none=True)
            loss=masked_loss(model(x),y,valid)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5)
            optimizer.step(); losses.append(float(loss.detach()))
        row=dict(epoch=epoch,loss=float(np.mean(losses)),seconds=time.monotonic()-t)
        if sampler:
            row['sampling_counts']=dict(sampler.counts)
        print(json.dumps(row),flush=True)
        if epoch%args.validate_every==0 or epoch==args.epochs:
            frame=score_cases(model,val_cases,manifest,args.device,THRESHOLDS,inference=inference)
            threshold,dice,recall=select_threshold(frame)
            row.update(validation_dice=dice,threshold=threshold)
            frame.to_csv(out/f'validation_epoch_{epoch:03d}.csv',index=False)
            checkpoint=dict(state_dict=model.state_dict(),width=args.width,threshold=threshold,
                training_ids=args.train,validation_ids=args.val,epoch=epoch,validation_dice=dice,
                validation_recall=recall,inference=inference,threshold_grid=THRESHOLDS,
                sources=manifest['sources'],spacing_xy=manifest['spacing_xy'],code_sha256=identity(),
                initialization='random; no pretrained weights',seed=args.seed)
            torch.save(checkpoint,out/f'epoch_{epoch:03d}.pt')
            if dice>best:
                best=dice
                torch.save(checkpoint,out/'best.pt')
            print(f'Validation mean Dice {dice:.5f} at threshold {threshold}; best {best:.5f}',flush=True)
        history.append(row)
        (out/'history.json').write_text(json.dumps(history,indent=2))
    print(f'Completed training; best validation Dice {best:.5f}. This is model-selection data, not independent test.',flush=True)


def evaluate(args):
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    manifest=checked_manifest(args.cache)
    if manifest['spacing_xy']!=checkpoint['spacing_xy']:
        raise ValueError('Preprocessing spacing differs from training')
    selected=args.cases or sorted(map(int,manifest['sources']))
    if not selected or len(set(selected))!=len(selected) or not set(selected)<=set(map(int,manifest['sources'])):
        raise ValueError('Evaluation requires unique, available patient IDs')
    known=set(checkpoint['training_ids'])|set(checkpoint['validation_ids'])
    if not args.development:
        if known&set(selected):
            raise ValueError('Independent test overlaps training/validation IDs; use --development for explicitly labeled development evaluation')
        trained_hashes={r[0]['sha256'] for c,r in checkpoint['sources'].items() if int(c) in known}
        if any(manifest['sources'][str(c)][0]['sha256'] in trained_hashes for c in selected):
            raise ValueError('Independent test contains a development CT under a different ID')
    out=Path(args.output)
    if out.exists():
        raise ValueError('Evaluation output exists; use a new directory')
    out.mkdir(parents=True)
    model=UNet(checkpoint['width']).to(args.device); model.load_state_dict(checkpoint['state_dict'])
    cases={c:Case(Path(args.cache)/f'case_{c:03d}') for c in selected}
    frame=score_cases(model,cases,manifest,args.device,[checkpoint['threshold']],out,inference=checkpoint_inference(checkpoint))
    frame.to_csv(out/'per_patient.csv',index=False)
    summary=dict(evaluation='development' if args.development else 'independent test',patients=selected,
                 mean_patient_dice=float(frame.dice.mean()),
                 mean_coverage=float(frame.recall.mean()) if frame.recall.notna().any() else None,
                 target_dice=.65,achieved=bool(frame.dice.mean()>=.65),
                 threshold=checkpoint['threshold'],checkpoint_sha256=file_hash(args.checkpoint),
                 training_ids=checkpoint['training_ids'],validation_ids=checkpoint['validation_ids'],
                 evaluation_code_sha256=identity(),
                 cache_manifest_sha256=file_hash(Path(args.cache)/'manifest.json'))
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','train','evaluate'])
    parser.add_argument('--data-dir',default='data/trainingDB')
    parser.add_argument('--cache',required=True)
    parser.add_argument('--output')
    parser.add_argument('--spacing',type=float,default=1.5)
    parser.add_argument('--train',nargs='+',type=int)
    parser.add_argument('--val',nargs='+',type=int)
    parser.add_argument('--cases',nargs='+',type=int)
    parser.add_argument('--checkpoint')
    parser.add_argument('--development',action='store_true')
    parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--steps',type=int,default=50)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--sampling',choices=['legacy','balanced'],default='legacy')
    parser.add_argument('--fold-manifest')
    parser.add_argument('--inference',choices=['whole','patch'],default='patch')
    parser.add_argument('--patch',type=int,default=96)
    parser.add_argument('--width',type=int,default=12)
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--validate-every',type=int,default=5)
    parser.add_argument('--threads',type=int,default=6)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.command!='prepare' and not args.output:
        parser.error('--output is required')
    if args.command=='evaluate' and not args.checkpoint:
        parser.error('--checkpoint is required')
    {'prepare':prepare,'train':train,'evaluate':evaluate}[args.command](args)


if __name__=='__main__':
    main()
