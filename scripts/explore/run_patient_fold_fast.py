#!/usr/bin/env python3
"""GPU fold training with mathematically equivalent compact validation scoring."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from train_tumor_net import predict
from psib.learning.data import Case, file_hash, native_probability, sample_patch
from psib.learning.inference import predict_volume
from psib.learning.sampling import BalancedSampler, attach_native_components
from psib.learning.volume import resample_volume, sample_volume
from psib.learning.unet import UNet, masked_loss
from psib.learning.unet3d import UNet3D
from psib.learning.selection import THRESHOLDS, select_threshold
from validation_cache import cached_scores
from psib.core.data_io import load_segmentation, _pairs
from psib.explore.glcm_classifier import lesion_masks, scoped_scores


def atomic_json(path,value):
    path=Path(path);temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False));temporary.replace(path)


def atomic_save(path,value):
    path=Path(path);temporary=path.with_suffix('.tmp')
    torch.save(value,temporary);temporary.replace(path)


def validate_fold(fold,records):
    parts=[fold[k] for k in ('training_ids','validation_ids','evaluation_ids')]
    if any(not p or len(p)!=len(set(p)) for p in parts):
        raise ValueError('Fold partitions must be nonempty and unique')
    flattened=sum(parts,[])
    if len(flattened)!=len(set(flattened)) or set(flattened)!=set(records):
        raise ValueError('Fold must partition the complete cohort without patient overlap')
    hashes=[records[c]['ct_sha256'] for c in flattened]
    if len(set(hashes))!=len(hashes):
        raise ValueError('Duplicate CT identity crosses patient boundaries')


def source_identity():
    root=Path(__file__).resolve().parents[2]
    files=sorted((root/'src/psib/learning').glob('*.py'))+[Path(__file__).resolve(),Path(__file__).with_name('validation_cache.py'),root/'scripts/explore/train_tumor_net.py',root/'src/psib/explore/glcm_classifier.py',root/'src/psib/core/data_io.py',root/'src/psib/core/morphology3d.py']
    records={str(p.relative_to(root)):file_hash(p) for p in files}
    return records,hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()


def load_cases(ids,records,args,config,with_components=False):
    pairs=_pairs(args.data_dir);cases={}
    for cid in ids:
        record=records[cid]
        hashes=[file_hash(p) for p in pairs[cid]]
        if hashes != [record['ct_sha256'],record['label_sha256']]:
            raise ValueError(f'Patient {cid}: source changed since fold creation')
        folder=Path(args.cache_root)/f'case_{cid:03d}'
        receipt=json.loads((folder/'receipt.json').read_text())
        if hashes != [r['sha256'] for r in receipt['sources']]:
            raise ValueError('Cache source identities differ')
        case=Case(folder/'cache')
        if case.meta['case_id']!=cid or case.meta['spacing_xy']!=1.5 or case.meta['shape']!=record['shape']:
            raise ValueError('Unexpected cached preprocessing geometry')
        if with_components:
            attach_native_components(case,load_segmentation(cid,args.data_dir),record['lesions'])
        if config['recipe']=='3d':
            case=resample_volume(case,config['spacing_z'])
        cases[cid]=case
        print(f'Loaded {cid}',flush=True)
    return cases


def make_model(config):
    if config['recipe']=='3d':
        return UNet3D(config['width'],pool_z=config['pool_z'])
    return UNet(config['width'])


def probability(model,case,config,device):
    if config['recipe']=='3d':
        output=predict_volume(model,case,device,shape=config['patch3d'])
    else:
        inference=dict(mode='whole' if config['recipe']=='baseline' else 'patch',size=config['patch2d'])
        output=predict(model,case,device,inference=inference)
    return native_probability(output,case.meta)


def validation(model,cases,config,args):
    rows=[]
    records={r['case_id']:r for r in json.loads(Path(args.folds).read_text())['patients']}
    for cid,case in cases.items():
        prob=probability(model,case,config,args.device)
        scores=cached_scores(prob,records[cid],args.data_dir,config['reference_cache'],THRESHOLDS,float(np.prod(case.meta['spacing'])))
        rows.extend(dict(case_id=cid,**score) for score in scores)
        print(f'Validated {cid}',flush=True)
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folds',required=True);p.add_argument('--fold',type=int,required=True)
    p.add_argument('--recipe',choices=['baseline','corrected','3d'],required=True)
    p.add_argument('--data-dir',default='data/fullDB');p.add_argument('--cache-root',required=True)
    p.add_argument('--output',required=True);p.add_argument('--resume',action='store_true')
    p.add_argument('--resume-from',help='Explicit migration from a completed-epoch checkpoint in another run')
    p.add_argument('--device',default='cuda');p.add_argument('--threads',type=int,default=6)
    p.add_argument('--epochs',type=int,default=60);p.add_argument('--steps',type=int,default=100)
    p.add_argument('--batch',type=int,default=2);p.add_argument('--width',type=int,default=12)
    p.add_argument('--patch2d',type=int,default=128);p.add_argument('--patch3d',type=int,nargs=3,default=[16,96,96])
    p.add_argument('--lr',type=float,default=.0005);p.add_argument('--validate-every',type=int,default=10)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--benchmark',action='store_true',help='Training-only throughput pilot; no checkpoint selection or outer evaluation')
    args=p.parse_args();torch.set_num_threads(args.threads)
    if min(args.epochs,args.steps,args.batch,args.validate_every)<1 or args.lr<=0:
        raise ValueError('Positive training parameters required')
    if args.patch2d<16 or args.patch2d%8 or any(s<8 for s in args.patch3d):
        raise ValueError('Invalid patch dimensions')
    if args.device!='cpu' and not torch.cuda.is_available():
        raise RuntimeError('Requested accelerator unavailable')
    cohort=json.loads(Path(args.folds).read_text());records={r['case_id']:r for r in cohort['patients']}
    fold=next(f for f in cohort['folds'] if f['fold']==args.fold);validate_fold(fold,records)
    sources,code_hash=source_identity()
    # Through-plane spacing and pooling use training patients only.
    spacing_z=max(1.5,float(np.median([records[c]['spacing'][2] for c in fold['training_ids']])))
    config={k:v for k,v in vars(args).items() if k not in ('resume','output')}
    config.update(split=fold,folds_sha256=file_hash(args.folds),code_sha256=code_hash,
        spacing_z=spacing_z,pool_z=[1,2,2] if spacing_z>2 else [2,2,2],
        initialization='random; no downloaded weights',selection_thresholds=THRESHOLDS,
        torch_version=str(torch.__version__),hip_version=torch.version.hip,
        reference_cache=str(Path(args.folds).resolve().parent/'reference_cache'))
    out=Path(args.output)
    if args.resume:
        if json.loads((out/'run.json').read_text())!=config:
            raise ValueError('Resume configuration or source changed')
    else:
        out.mkdir(parents=True,exist_ok=False);atomic_json(out/'run.json',config)
        root=Path(__file__).resolve().parents[2]
        for path in sources:
            target=out/'source'/path;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/path,target)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    train_ids=fold['training_ids']
    # A technical pilot needs only a few training examples and cannot score outer patients.
    if args.benchmark:
        positives=[c for c in train_ids if records[c]['eligible_volume_ml']>0]
        healthy=[c for c in train_ids if records[c]['eligible_volume_ml']==0]
        train_ids=positives[:2]+healthy[:1]
    train_cases=load_cases(train_ids,records,args,config,args.recipe!='baseline')
    val_cases={} if args.benchmark else load_cases(fold['validation_ids'],records,args,config)
    sampler=BalancedSampler(train_cases) if args.recipe!='baseline' else None
    model=make_model(config).to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    start_epoch=1;best=-1.;history=[]
    if args.resume or args.resume_from:
        checkpoint_path=out/'last.pt' if args.resume else Path(args.resume_from)
        saved=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        if not args.resume:
            parent=saved['config']
            for key in ('split','folds_sha256','recipe','width','patch2d','patch3d','lr','steps','batch','validate_every','seed','spacing_z','pool_z','benchmark'):
                if parent[key]!=config[key]:
                    raise ValueError(f'Migration changed training protocol field: {key}')
            if saved['epoch']>=args.epochs:
                raise ValueError('Parent run is already complete; reuse its selected model')
            atomic_json(out/'migration.json',dict(parent_checkpoint=str(checkpoint_path.resolve()),
                parent_sha256=file_hash(checkpoint_path),parent_config=parent,start_epoch=saved['epoch']+1,
                device=args.device,torch_version=str(torch.__version__),hip_version=torch.version.hip,
                note='Optimizer and sampler states preserved; cross-device execution is not bitwise reproducible'))
            previous_best=checkpoint_path.parent/'best.pt'
            if previous_best.exists():shutil.copy2(previous_best,out/'best.pt')
        model.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer'])
        rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng'])
        if args.device!='cpu':
            if saved['accelerator_rng']:torch.cuda.set_rng_state_all(saved['accelerator_rng'])
            else:torch.cuda.manual_seed_all(args.seed)
        start_epoch=saved['epoch']+1;best=saved['best'];history=saved['history']
        if sampler: sampler.counts=Counter(saved['sampling_counts'])
    began=time.monotonic()
    for epoch in range(start_epoch,args.epochs+1):
        model.train();losses=[];epoch_start=time.monotonic()
        for step in range(args.steps):
            if args.recipe=='baseline':
                patches=[sample_patch(train_cases[int(rng.choice(train_ids))],rng,args.patch2d) for _ in range(args.batch)]
            elif args.recipe=='corrected':
                patches=[sampler.patch2d(rng,args.patch2d) for _ in range(args.batch)]
            else:
                patches=[sample_volume(sampler,rng,args.patch3d) for _ in range(args.batch)]
            x,y,valid=[torch.from_numpy(np.stack(v)).to(args.device) for v in zip(*patches)]
            optimizer.zero_grad(set_to_none=True);loss=masked_loss(model(x),y,valid)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            optimizer.step();losses.append(float(loss.detach()))
        row=dict(epoch=epoch,loss=float(np.mean(losses)),training_seconds=time.monotonic()-epoch_start)
        checkpoint=dict(state_dict=model.state_dict(),config=config,epoch=epoch)
        if not args.benchmark and (epoch%args.validate_every==0 or epoch==args.epochs):
            frame=validation(model,val_cases,config,args)
            threshold,dice,recall=select_threshold(frame)
            frame.to_csv(out/f'validation_{epoch:03d}.csv',index=False)
            row.update(validation_dice=dice,validation_recall=recall,threshold=threshold)
            checkpoint.update(threshold=threshold,validation_dice=dice,validation_recall=recall)
            atomic_save(out/f'epoch_{epoch:03d}.pt',checkpoint)
            if dice>best:
                best=dice;atomic_save(out/'best.pt',checkpoint)
        history.append(row)
        checkpoint.update(optimizer=optimizer.state_dict(),numpy_rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),accelerator_rng=torch.cuda.get_rng_state_all() if args.device!='cpu' else [],
            history=history,best=best,sampling_counts=dict(sampler.counts) if sampler else {})
        atomic_save(out/'last.pt',checkpoint);atomic_json(out/'history.json',history)
        print(json.dumps(row),flush=True)
    atomic_json(out/'completed.json',dict(epochs=args.epochs,benchmark=args.benchmark,seconds_this_session=time.monotonic()-began,
        sampling_counts=dict(sampler.counts) if sampler else {},peak_gpu_bytes=torch.cuda.max_memory_allocated() if args.device!='cpu' else None))


if __name__=='__main__':
    main()
