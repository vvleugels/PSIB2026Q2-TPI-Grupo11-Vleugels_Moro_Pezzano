"""Exact scoped validation using compact liver indices and shared reference caches."""
from functools import lru_cache
import fcntl
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from psib.core.data_io import load_segmentation, _pairs
from psib.learning.data import file_hash


def threshold_scores(values,truth,thresholds,pixel_volume):
    values=np.asarray(values);truth=np.asarray(truth,dtype=bool)
    thresholds=list(thresholds)
    grid=np.asarray(thresholds,dtype=values.dtype)
    if values.ndim!=1 or values.shape!=truth.shape or not np.isfinite(values).all():
        raise ValueError('Finite aligned one-dimensional probabilities and targets required')
    if not len(grid) or np.any(grid[1:]<=grid[:-1]):
        raise ValueError('Strictly increasing thresholds required')
    # Match NumPy array >= Python-float comparison: cast grid to probability dtype.
    bins=np.searchsorted(grid,values,side='right')
    counts=np.bincount(bins,minlength=len(grid)+1)
    positive=np.bincount(bins[truth],minlength=len(grid)+1)
    predicted=np.cumsum(counts[::-1])[::-1][1:]
    intersections=np.cumsum(positive[::-1])[::-1][1:]
    reference=int(truth.sum());rows=[]
    for threshold,pred,tp in zip(thresholds,predicted,intersections):
        pred,tp=int(pred),int(tp)
        rows.append(dict(threshold=threshold,dice=2*tp/(pred+reference) if pred+reference else 1.,
            recall=tp/reference if reference else float('nan'),tp=tp,predicted=pred,reference=reference,
            fp=pred-tp,fp_volume=(pred-tp)*pixel_volume))
    return rows


def build_reference(record,data_dir,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    cid=record['case_id'];folder=root/f'case_{cid:03d}'
    with (root/f'case_{cid:03d}.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        receipt=folder/'reference.json'
        if receipt.exists():return folder
        labels=load_segmentation(cid,data_dir)
        if file_hash(_pairs(data_dir)[cid][1])!=record['label_sha256']:
            raise ValueError('Reference label source changed')
        components,count=ndi.label(labels==2,structure=np.ones((3,3,3),bool))
        if count!=len(record['lesions']):raise ValueError('Reference component count differs')
        sizes=np.bincount(components.ravel(),minlength=count+1)
        eligible=np.zeros(count+1,dtype=bool);ignored=np.zeros_like(eligible)
        for lesion in record['lesions']:
            lid=lesion['component_id']
            if int(sizes[lid])!=lesion['reference_voxels']:
                raise ValueError('Native lesion identity differs from frozen manifest')
            eligible[lid]=lesion['diameter_mm']>=10
            ignored[lid]=lesion['diameter_mm']<10
        indices=np.flatnonzero(labels.ravel()>0)
        ids=components.ravel()[indices]
        keep=~ignored[ids]
        indices=indices[keep];truth=eligible[ids[keep]]
        indices=indices.astype(np.int32 if labels.size<2**31 else np.int64)
        folder.mkdir(exist_ok=True)
        for name,array in (('indices',indices),('truth',truth)):
            temporary=folder/f'{name}.tmp.npy';np.save(temporary,array);temporary.replace(folder/f'{name}.npy')
        result=dict(case_id=cid,label_sha256=record['label_sha256'],shape=list(labels.shape),
            lesions=record['lesions'],files={name:file_hash(folder/name) for name in ('indices.npy','truth.npy')})
        temporary=folder/'reference.tmp';temporary.write_text(json.dumps(result));temporary.replace(receipt)
    return folder


@lru_cache(maxsize=256)
def read_reference(folder,label_hash,lesions_json):
    folder=Path(folder);receipt=json.loads((folder/'reference.json').read_text())
    if receipt['label_sha256']!=label_hash or receipt['lesions']!=json.loads(lesions_json):
        raise ValueError('Reference cache belongs to different labels or lesion definitions')
    for name,digest in receipt['files'].items():
        if file_hash(folder/name)!=digest:raise ValueError('Reference cache artifact changed')
    return np.load(folder/'indices.npy',mmap_mode='r'),np.load(folder/'truth.npy',mmap_mode='r'),receipt['shape']


def cached_scores(probability,record,data_dir,root,thresholds,pixel_volume):
    folder=build_reference(record,data_dir,root)
    indices,truth,shape=read_reference(str(folder),record['label_sha256'],json.dumps(record['lesions'],sort_keys=True))
    if list(probability.shape)!=shape:raise ValueError('Probability geometry differs from reference')
    return threshold_scores(probability.ravel()[indices],truth,thresholds,pixel_volume)
