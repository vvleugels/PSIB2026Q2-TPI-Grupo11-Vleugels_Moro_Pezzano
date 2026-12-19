"""Overlapping prediction tiles with strictly positive blending at every voxel."""
import numpy as np
import torch
from torch.nn import functional as F


def tile_starts(length, size, stride):
    if length < 1 or size < 1 or not 1 <= stride <= size:
        raise ValueError('Positive dimensions and stride <= size required')
    last = max(0, length-size)
    return sorted(set(range(0, last+1, stride)) | {last})


@torch.no_grad()
def predict_patches(model, case, device='cpu', size=128, batch=4, overlap=.5):
    if size < 16 or size % 8 or batch < 1 or not 0 <= overlap < 1:
        raise ValueError('Patch >=16 divisible by 8, positive batch, overlap in [0,1) required')
    model.eval()
    stride=max(1, int(size*(1-overlap)))
    shape=case.ct.shape
    result=np.zeros(shape, dtype=np.float32)
    h,w=shape[-2:]
    # Floor avoids zero-weight corners even with no overlap.
    axis=np.maximum(np.hanning(size), .05).astype(np.float32)
    weight=axis[:,None]*axis[None,:]
    positions=[(a,b) for a in tile_starts(h,size,stride) for b in tile_starts(w,size,stride)]
    for z in case.liver_z:
        x=np.pad(case.channels(int(z)), ((0,0),(0,max(0,size-h)),(0,max(0,size-w))))
        numerator=np.zeros(x.shape[-2:],dtype=np.float32)
        denominator=np.zeros_like(numerator)
        for start in range(0,len(positions),batch):
            coords=positions[start:start+batch]
            tiles=np.stack([x[:,a:a+size,b:b+size] for a,b in coords])
            probabilities=model(torch.from_numpy(tiles).to(device)).sigmoid().cpu().numpy()
            if not np.isfinite(probabilities).all():
                raise ValueError('Nonfinite prediction probabilities')
            for (a,b),probability in zip(coords,probabilities):
                numerator[a:a+size,b:b+size]+=probability*weight
                denominator[a:a+size,b:b+size]+=weight
        if not (denominator[:h,:w]>0).all():
            raise RuntimeError('Prediction tiles left uncovered voxels')
        result[z]=numerator[:h,:w]/denominator[:h,:w]
    return result


def checkpoint_inference(checkpoint):
    """Historical models retain whole-crop behavior unless explicitly recalibrated."""
    return checkpoint.get('inference', {'mode':'whole'})


@torch.no_grad()
def predict_volume(model,case,device='cpu',shape=(16,96,96),overlap=.5):
    from itertools import product
    from psib.learning.volume import volume_channels
    if len(shape)!=3 or any(s<1 for s in shape) or not 0<=overlap<1:
        raise ValueError('Three positive patch dimensions and overlap in [0,1) required')
    model.eval()
    original=case.ct.shape
    channels=volume_channels(case)
    channels=np.pad(channels,[(0,0)]+[(0,max(0,s-n)) for s,n in zip(shape,original)])
    numerator=np.zeros(channels.shape[1:],dtype=np.float32)
    denominator=np.zeros_like(numerator)
    axes=[np.maximum(np.hanning(s),.05).astype(np.float32) for s in shape]
    weight=axes[0][:,None,None]*axes[1][None,:,None]*axes[2][None,None,:]
    starts=[tile_starts(n,s,max(1,int(s*(1-overlap)))) for n,s in zip(original,shape)]
    for position in product(*starts):
        box=tuple(slice(a,a+s) for a,s in zip(position,shape))
        tensor=torch.from_numpy(channels[(slice(None),)+box][None]).to(device)
        probability=model(tensor).sigmoid()[0].cpu().numpy()
        if not np.isfinite(probability).all():
            raise ValueError('Nonfinite volumetric predictions')
        numerator[box]+=probability*weight;denominator[box]+=weight
    crop=tuple(slice(0,n) for n in original)
    if not (denominator[crop]>0).all():
        raise RuntimeError('Uncovered 3D voxels')
    return numerator[crop]/denominator[crop]
