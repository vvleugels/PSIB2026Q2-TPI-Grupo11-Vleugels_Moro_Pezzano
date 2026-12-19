"""Explicit lesion and healthy-center sampling, with achieved exposure counts."""
from collections import Counter
import numpy as np
from scipy import ndimage as ndi


def extract_patch(array, center, shape):
    """Extract trailing spatial dimensions, zero-padding beyond the image."""
    shape=np.asarray(shape,dtype=int); center=np.asarray(center,dtype=int)
    start=center-shape//2; end=start+shape
    dimensions=np.asarray(array.shape[-len(shape):])
    low=np.maximum(start,0); high=np.minimum(end,dimensions)
    slices=tuple(slice(int(a),int(b)) for a,b in zip(low,high))
    cropped=array[(...,)+slices]
    padding=[(0,0)]*(array.ndim-len(shape))+[(int(a),int(b)) for a,b in zip(low-start,end-high)]
    return np.pad(cropped,padding)


class BalancedSampler:
    """Select size bin, then patient, then lesion; negative patches contain no tumor.

    Each case supplies a resampled component map and native-diameter records.
    Components disappearing in resampling are counted and cannot be sampled.
    """
    def __init__(self,cases):
        self.cases=cases; self.groups={0:{},1:{}}; self.counts=Counter()
        for cid,case in cases.items():
            case.lesion_objects=ndi.find_objects(case.components)
            for record in case.lesions:
                diameter=record['diameter_mm']; lid=record['component_id']
                if diameter<10:
                    continue
                if lid>len(case.lesion_objects) or case.lesion_objects[lid-1] is None:
                    self.counts['disappeared_eligible_lesions']+=1
                    continue
                self.groups[int(diameter>=20)].setdefault(cid,[]).append(lid)
        self.healthy_cases=[cid for cid,c in cases.items() if not c.target.any()]
        if not any(self.groups.values()):
            raise ValueError('No eligible lesions available for balanced sampling')

    def center(self,rng,shape,positive_probability=.65):
        positive=rng.random()<positive_probability
        if positive:
            group=int(rng.choice([g for g,patients in self.groups.items() if patients]))
            cid=int(rng.choice(list(self.groups[group])))
            lid=int(rng.choice(self.groups[group][cid])); case=self.cases[cid]
            obj=case.lesion_objects[lid-1]
            coords=np.argwhere(case.components[obj]==lid)
            center=coords[rng.integers(len(coords))]+np.array([s.start for s in obj])
            kind='positive_10_20' if group==0 else 'positive_20_plus'
        else:
            # Half the negative requests preferentially use tumor-free patients.
            pool=self.healthy_cases if self.healthy_cases and rng.random()<.5 else list(self.cases)
            for _ in range(256):
                cid=int(rng.choice(pool));case=self.cases[cid]
                z=int(rng.choice(case.liver_z))
                coords=np.argwhere(case.liver[z]&~case.target[z]&~case.ignore[z])
                if not len(coords):
                    continue
                center=np.r_[z,coords[rng.integers(len(coords))]]
                # For 2D, inspect only the supervised center slice.
                excluded=case.target|case.ignore if len(shape)==3 else case.target[z]|case.ignore[z]
                location=center if len(shape)==3 else center[1:]
                if not extract_patch(excluded,location,shape).any():
                    break
            else:
                raise ValueError('Unable to find a genuinely tumor-free negative patch')
            kind='negative_tumor_free_patient' if cid in self.healthy_cases else 'negative_liver'
        self.counts[kind]+=1; self.counts[f'patient_{cid}']+=1
        return cid,center,kind

    def patch2d(self,rng,size):
        cid,center,kind=self.center(rng,(size,size));case=self.cases[cid];z=int(center[0])
        x=extract_patch(case.channels(z),center[1:],(size,size))
        y=extract_patch(case.target[z],center[1:],(size,size))
        valid=extract_patch(case.liver[z]&~case.ignore[z],center[1:],(size,size))
        if kind.startswith('positive') and not y.any():
            raise RuntimeError('Selected lesion did not intersect positive patch')
        k=int(rng.integers(4));x=np.rot90(x,k,axes=(1,2));y=np.rot90(y,k);valid=np.rot90(valid,k)
        if rng.random()<.5:
            x=x[:,:,::-1];y=y[:,::-1];valid=valid[:,::-1]
        x=x.copy();x[:3]=x[:3]*rng.uniform(.9,1.1)+rng.normal(0,.04)
        x[:4]+=rng.normal(0,.015,x[:4].shape)
        return x.copy(),y.copy(),valid.copy()


def attach_native_components(case, labels, records):
    """Map native 26-connected IDs to cached geometry; diameter bins stay native."""
    components,_=ndi.label(labels==2,structure=np.ones((3,3,3),bool))
    box=tuple(slice(a,b) for a,b in zip(case.meta['low'],case.meta['high']))
    cropped=np.moveaxis(components[box],2,0)
    case.components=ndi.zoom(cropped,np.array(case.ct.shape)/cropped.shape,order=0,prefilter=False)
    case.lesions=records
    eligible=[r['component_id'] for r in records if r['diameter_mm']>=10]
    if not np.array_equal(np.isin(case.components,eligible),case.target):
        raise ValueError('Native lesion IDs do not reproduce cached target mask')
