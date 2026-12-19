#!/usr/bin/env python3
"""Freeze nested patient folds using verified source identities and saved GT lesions."""
import argparse
import json
from pathlib import Path
import sys
import nibabel as nib
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))
from psib.core.data_io import _pairs
from psib.learning.data import file_hash
from psib.learning.folds import make_folds


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--reference-results', required=True)
    parser.add_argument('--output', required=True)
    args=parser.parse_args()
    output=Path(args.output)
    if output.exists():
        raise ValueError('Refusing to redraw existing folds')
    records=[]
    for cid, pair in sorted(_pairs(args.data).items()):
        folder=Path(args.reference_results)/f'case_{cid:03d}'
        receipt=json.loads((folder/'receipt.json').read_text())
        hashes=[file_hash(p) for p in pair]
        if hashes != [r['sha256'] for r in receipt['sources']]:
            raise ValueError(f'Case {cid}: saved reference source mismatch')
        images=[nib.as_closest_canonical(nib.load(str(p))) for p in pair]
        if images[0].shape != images[1].shape or not np.allclose(images[0].affine, images[1].affine, atol=1e-4):
            raise ValueError(f'Case {cid}: geometry mismatch')
        spacing=nib.affines.voxel_sizes(images[0].affine)
        lesions=json.loads((folder/'lesions.json').read_text())
        records.append(dict(case_id=cid, ct_sha256=hashes[0], label_sha256=hashes[1],
            sources=[str(p.resolve()) for p in pair], shape=list(images[0].shape),
            affine=images[0].affine.tolist(), spacing=spacing.tolist(),
            eligible_volume_ml=sum(r['reference_voxels'] for r in lesions if r['diameter_mm']>=10)*float(np.prod(spacing))/1000,
            lesions=[{k:r[k] for k in ('component_id','diameter_mm','reference_voxels')} for r in lesions]))
        print(f'verified {cid}', flush=True)
    if len(records)!=131:
        raise ValueError(f'Expected complete 131-patient cohort, got {len(records)}')
    result=make_folds(records)
    result['patients']=records
    result['reference_results']=str(Path(args.reference_results).resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against concurrent split writers.
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(f'Saved {output}', flush=True)


if __name__=='__main__':
    main()
