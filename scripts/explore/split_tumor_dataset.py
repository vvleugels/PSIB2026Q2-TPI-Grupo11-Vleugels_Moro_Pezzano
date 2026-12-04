#!/usr/bin/env python3
"""Reserve new patients before training; previously explored patients cannot be final test."""
import argparse
import json
from pathlib import Path
import numpy as np
from train_tumor_net import checked_manifest, file_hash


def make_split(manifest,previous,seed=2026,test_count=4,val_count=4):
    ids=sorted(map(int,manifest['sources']))
    explored=set(map(int,previous['sources']))
    hashes={row[0]['sha256'] for row in previous['sources'].values()}
    unseen=[c for c in ids if c not in explored and manifest['sources'][str(c)][0]['sha256'] not in hashes]
    if test_count<1 or val_count<1 or len(unseen)<test_count or len(ids)<test_count+val_count+2:
        raise ValueError('Insufficient new patients for the requested test/validation split')
    rng=np.random.default_rng(seed)
    test=sorted(map(int,rng.choice(unseen,test_count,replace=False)))
    remaining=[c for c in ids if c not in test]
    val=sorted(map(int,rng.choice(remaining,val_count,replace=False)))
    train=sorted(set(remaining)-set(val))
    return dict(seed=seed,training_ids=train,validation_ids=val,test_ids=test,
                rule='final test restricted to previously unexplored patient IDs and CT hashes')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',required=True)
    p.add_argument('--previous-cache',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--test-count',type=int,default=4)
    p.add_argument('--val-count',type=int,default=4)
    p.add_argument('--seed',type=int,default=2026)
    args=p.parse_args();out=Path(args.output)
    if out.exists():
        raise ValueError('Split already exists; do not redraw the split based on model outcomes')
    manifest=checked_manifest(args.cache)
    previous=json.loads((Path(args.previous_cache)/'manifest.json').read_text())
    split=make_split(manifest,previous,args.seed,args.test_count,args.val_count)
    split['manifest_sha256']=file_hash(Path(args.cache)/'manifest.json')
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(split,indent=2))
    print(json.dumps(split,indent=2))


if __name__=='__main__':
    main()
