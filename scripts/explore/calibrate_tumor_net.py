#!/usr/bin/env python3
"""Select a threshold on the checkpoint's validation patients, never test patients."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from train_tumor_net import Case, UNet, score_cases, file_hash


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--cache',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--min-recall',type=float,default=0.)
    p.add_argument('--threads',type=int,default=6)
    args=p.parse_args();torch.set_num_threads(args.threads)
    if not 0<=args.min_recall<=1:
        raise ValueError('min-recall must lie in [0,1]')
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    manifest=json.loads((Path(args.cache)/'manifest.json').read_text())
    ids=checkpoint['validation_ids']
    if set(ids)&set(checkpoint['training_ids']):
        raise ValueError('Invalid checkpoint: overlapping training and validation patients')
    for c in ids:
        if manifest['sources'][str(c)]!=checkpoint['sources'][str(c)]:
            raise ValueError('Calibration must use the original validation sources')
        for record in manifest['sources'][str(c)]:
            if file_hash(record['path'])!=record['sha256']:
                raise ValueError('Validation source changed since preparation')
    if manifest['spacing_xy']!=checkpoint['spacing_xy']:
        raise ValueError('Calibration preprocessing differs from training')
    output=Path(args.output)
    if output.exists():
        raise ValueError('Calibration output already exists')
    output.mkdir(parents=True)
    model=UNet(checkpoint['width']);model.load_state_dict(checkpoint['state_dict'])
    cases={c:Case(Path(args.cache)/f'case_{c:03d}') for c in ids}
    thresholds=np.round(np.arange(.1,.901,.05),2).tolist()
    frame=score_cases(model,cases,manifest,'cpu',thresholds)
    frame.to_csv(output/'validation_thresholds.csv',index=False)
    means=frame.groupby('threshold')[['dice','recall']].mean()
    candidates=means[means.recall>=args.min_recall]
    if candidates.empty:
        raise ValueError('No tested threshold meets the coverage floor; no calibrated checkpoint saved')
    threshold=float(candidates.dice.idxmax())
    checkpoint.update(threshold=threshold,validation_dice=float(means.loc[threshold,'dice']),
                      validation_recall=float(means.loc[threshold,'recall']),
                      calibration=dict(source_checkpoint_sha256=file_hash(args.checkpoint),
                                       minimum_recall=args.min_recall,threshold_grid=thresholds))
    torch.save(checkpoint,output/'calibrated.pt')
    result={k:checkpoint[k] for k in ['threshold','validation_dice','validation_recall','calibration']}
    (output/'selection.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
