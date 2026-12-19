"""Volumetric inputs in Z,X,Y order, preserving native reconstruction metadata."""
from types import SimpleNamespace
import numpy as np
from scipy import ndimage as ndi
from psib.learning.sampling import extract_patch


def resample_volume(case, spacing_z):
    if not np.isfinite(spacing_z) or spacing_z<=0:
        raise ValueError('Positive finite z spacing required')
    factor=(case.meta['spacing'][2]/spacing_z,1,1)
    values={}
    for name in ('ct','liver','target','ignore'):
        source=np.asarray(getattr(case,name))
        values[name]=ndi.zoom(source.astype(np.float32) if name=='ct' else source,factor,
            order=1 if name=='ct' else 0,prefilter=False)
    meta={**case.meta,'spacing_z':spacing_z}
    volume=SimpleNamespace(meta=meta,**values)
    volume.liver_z=np.flatnonzero(volume.liver.any(axis=(1,2)))
    if hasattr(case,'components'):
        volume.components=ndi.zoom(case.components,factor,order=0,prefilter=False)
        volume.lesions=case.lesions
    return volume


def volume_channels(case):
    ct=np.asarray(case.ct,dtype=np.float32)
    return np.stack(((ct-75)/150,np.clip((ct-case.meta['center'])/75,-3,3),case.liver.astype(np.float32)))


def sample_volume(sampler,rng,shape):
    cid,center,kind=sampler.center(rng,shape)
    case=sampler.cases[cid]
    # Extract CT first to avoid constructing full-volume multi-channel arrays per draw.
    ct=extract_patch(np.asarray(case.ct,dtype=np.float32),center,shape)
    liver=extract_patch(case.liver,center,shape)
    x=np.stack(((ct-75)/150,np.clip((ct-case.meta['center'])/75,-3,3),liver.astype(np.float32)))
    # Set padding to the same zero-channel values used during inference.
    inside=extract_patch(np.ones_like(case.liver),center,shape)
    x[:,~inside]=0
    y=extract_patch(case.target,center,shape)
    valid=extract_patch(case.liver&~case.ignore,center,shape)
    if kind.startswith('positive') and not y.any():
        raise RuntimeError('Selected 3D lesion missing from target patch')
    for axis in (0,1,2):
        if rng.random()<.5:
            x=np.flip(x,axis+1); y=np.flip(y,axis);valid=np.flip(valid,axis)
    x=x.copy();x[:2]+=rng.normal(0,.015,x[:2].shape)
    return x.copy(),y.copy(),valid.copy()
