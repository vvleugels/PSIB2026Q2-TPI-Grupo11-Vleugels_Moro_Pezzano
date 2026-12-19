#!/usr/bin/env python3
"""Frozen-model diagnostic on its original validation patients only."""
import argparse
import json
from pathlib import Path
import torch
from train_tumor_net import Case, UNet, score_cases, file_hash, identity
from psib.learning.selection import THRESHOLDS, select_threshold


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--cache-root',required=True)
    p.add_argument('--data-dir',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    torch.set_num_threads(6)
    out=Path(args.output)
    if out.exists():
        raise ValueError('Output already exists')
    cp=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    ids=cp['validation_ids']
    cases={}
    from psib.core.data_io import _pairs
    pairs=_pairs(args.data_dir)
    for cid in ids:
        folder=Path(args.cache_root)/f'case_{cid:03d}'
        receipt=json.loads((folder/'receipt.json').read_text())
        hashes=[file_hash(path) for path in pairs[cid]]
        if hashes != [r['sha256'] for r in receipt['sources']] or hashes != [r['sha256'] for r in cp['sources'][str(cid)]]:
            raise ValueError('Diagnostic source mismatch')
        cases[cid]=Case(folder/'cache')
        if cases[cid].meta['spacing_xy']!=cp['spacing_xy']:
            raise ValueError('Diagnostic spacing mismatch')
    model=UNet(cp['width']);model.load_state_dict(cp['state_dict'])
    out.mkdir(parents=True)
    results={}
    for mode in ('whole','patch'):
        inference=dict(mode=mode,size=128,overlap=.5)
        thresholds=sorted(set(THRESHOLDS+[cp['threshold']]))
        frame=score_cases(model,cases,{'data_dir':args.data_dir},'cpu',thresholds,inference=inference)
        frame.to_csv(out/f'{mode}.csv',index=False)
        fixed=frame[frame.threshold==cp['threshold']]
        threshold,dice,recall=select_threshold(frame)
        results[mode]=dict(fixed_threshold=cp['threshold'],fixed_dice=float(fixed.dice.mean()),
            fixed_coverage=float(fixed.recall.mean()),selected_threshold=threshold,selected_dice=dice,selected_coverage=recall)
    report=dict(checkpoint_sha256=file_hash(args.checkpoint),code_sha256=identity(),patients=ids,
        interpretation='Original two-patient validation diagnostic only; not outer-fold evidence',results=results)
    (out/'comparison.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
