"""Physical CT preprocessing. Tumor labels are targets only, never input channels."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy import ndimage as ndi
from psib.core.data_io import _pairs, load_case
from psib.explore.glcm_classifier import lesion_masks

SCHEMA = 1


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def source_records(data_dir):
    return {str(c): [{'path': str(p.resolve()), 'sha256': file_hash(p)} for p in pair]
            for c, pair in sorted(_pairs(data_dir).items())}


def prepare_case(case, data_dir, output, spacing_xy=1.5):
    if spacing_xy <= 0:
        raise ValueError('spacing_xy must be positive')
    hu, labels, spacing = load_case(case, data_dir)
    if not np.isfinite(hu).all():
        raise ValueError('CT contains nonfinite values')
    liver = labels > 0
    if not liver.any():
        raise ValueError(f'Case {case} has no supplied liver')
    scope = lesion_masks(labels, spacing)
    coords = np.where(liver)
    margin = np.ceil(12/np.array(spacing)).astype(int)
    low = np.maximum([a.min() for a in coords]-margin, 0)
    high = np.minimum([a.max()+1 for a in coords]+margin, hu.shape)
    box = tuple(slice(int(a), int(b)) for a,b in zip(low,high))
    # Robust patient intensity reference uses ALL supplied liver, never tumor class.
    center = float(np.median(hu[liver]))
    zoom = (spacing[0]/spacing_xy, spacing[1]/spacing_xy, 1)
    ct = ndi.zoom(np.clip(hu[box], -150, 300), zoom, order=1, prefilter=False)
    lm = ndi.zoom(liver[box].astype(np.uint8), zoom, order=0, prefilter=False).astype(bool)
    target = ndi.zoom(scope.target[box].astype(np.uint8), zoom, order=0, prefilter=False).astype(bool)
    ignore = ndi.zoom(scope.ignore[box].astype(np.uint8), zoom, order=0, prefilter=False).astype(bool)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    # Z,X,Y makes whole axial planes contiguous and mmap-friendly.
    for name, array in [('ct',ct.astype(np.float16)), ('liver',lm), ('target',target), ('ignore',ignore)]:
        np.save(output/f'{name}.npy', np.moveaxis(array,2,0))
    meta = dict(case_id=int(case), shape=list(hu.shape), spacing=list(spacing),
                low=low.tolist(), high=high.tolist(), center=center,
                spacing_xy=spacing_xy, neighbor_step=max(1,int(round(3/spacing[2]))),
                eligible_lesions=sum(r['eligible'] for r in scope.lesions),
                ignored_lesions=sum(not r['eligible'] for r in scope.lesions))
    (output/'meta.json').write_text(json.dumps(meta,indent=2))
    return meta


class Case:
    def __init__(self, path):
        path=Path(path)
        self.meta=json.loads((path/'meta.json').read_text())
        for name in ('ct','liver','target','ignore'):
            setattr(self,name,np.load(path/f'{name}.npy',mmap_mode='r'))
        self.positive_z=np.flatnonzero(self.target.any(axis=(1,2)))
        self.liver_z=np.flatnonzero(self.liver.any(axis=(1,2)))

    def channels(self,z):
        step=self.meta['neighbor_step']
        planes=np.asarray(self.ct[np.clip([z-step,z,z+step],0,len(self.ct)-1)],dtype=np.float32)
        raw=(planes-75)/150
        relative=np.clip((planes[1]-self.meta['center'])/75,-3,3)
        return np.concatenate([raw,relative[None],self.liver[z][None].astype(np.float32)])


def native_probability(probability, meta):
    """Return probabilities in the original canonical voxel geometry."""
    low,high=meta['low'],meta['high']
    native_shape=tuple(b-a for a,b in zip(low,high))
    coarse=np.moveaxis(probability,0,2)
    native=ndi.zoom(coarse,np.array(native_shape)/coarse.shape,order=1,prefilter=False)
    result=np.zeros(meta['shape'],dtype=np.float32)
    result[tuple(slice(a,b) for a,b in zip(low,high))]=native
    return result


def sample_patch(case,rng,size):
    positive = len(case.positive_z) and rng.random()<.65
    z=int(rng.choice(case.positive_z if positive else case.liver_z))
    coords=np.argwhere(case.target[z] if positive else case.liver[z])
    center=coords[rng.integers(len(coords))] + rng.integers(-size//4,size//4+1,size=2)
    x=case.channels(z); y=np.asarray(case.target[z]); valid=np.asarray(case.liver[z]&~case.ignore[z])
    pad=size
    x=np.pad(x,((0,0),(pad,pad),(pad,pad)),constant_values=0)
    y=np.pad(y,pad); valid=np.pad(valid,pad)
    start=np.maximum(center+pad-size//2,0)
    start=np.minimum(start,np.array(y.shape)-size)
    a,b=map(int,start)
    x=x[:,a:a+size,b:b+size]; y=y[a:a+size,b:b+size]; valid=valid[a:a+size,b:b+size]
    k=int(rng.integers(4)); x=np.rot90(x,k,axes=(1,2)); y=np.rot90(y,k); valid=np.rot90(valid,k)
    if rng.random()<.5:
        x=x[:,:,::-1]; y=y[:,::-1]; valid=valid[:,::-1]
    x=x.copy(); x[:3]=x[:3]*rng.uniform(.9,1.1)+rng.normal(0,.04)
    x[:4]+=rng.normal(0,.015,x[:4].shape)
    return x.copy(),y.copy(),valid.copy()
