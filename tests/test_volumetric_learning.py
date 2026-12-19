import unittest
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from psib.learning.unet3d import UNet3D
from psib.learning.unet import masked_loss
from psib.learning.sampling import BalancedSampler, extract_patch


class VolumetricLearningTests(unittest.TestCase):
    def test_anisotropic_shapes_and_ignored_gradients(self):
        torch.set_num_threads(2)
        model=UNet3D(width=4)
        x=torch.randn(1,3,5,19,23)
        logits=model(x)
        self.assertEqual(tuple(logits.shape),(1,5,19,23))
        logits.retain_grad()
        valid=torch.ones_like(logits,dtype=torch.bool);valid[:,:,:3]=False
        loss=masked_loss(logits,torch.zeros_like(logits),valid);loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(logits.grad[:,:,:3].abs().sum()),0.)
        self.assertGreater(float(logits.grad[:,:,3:].abs().sum()),0.)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_extract_padding_keeps_center(self):
        array=np.ones((2,3,5))
        patch=extract_patch(array,(0,0),(8,8))
        self.assertEqual(patch.shape,(2,8,8))
        self.assertEqual(patch[:,4,4].sum(),2)
        self.assertEqual(patch.sum(),24) # 3 rows and 4 visible columns per channel

    def test_lesions_balanced_and_negative_targets_empty(self):
        components=np.zeros((2,80,80),dtype=np.int32)
        components[:,10:12,10:12]=1;components[:,30:50,30:50]=2
        def make_case(comp):
            target=comp>0
            return SimpleNamespace(components=comp, target=target,ignore=np.zeros_like(target),
                liver=np.ones_like(target),liver_z=np.arange(2),
                channels=lambda z:np.zeros((5,80,80),dtype=np.float32),
                lesions=[dict(component_id=1,diameter_mm=12),dict(component_id=2,diameter_mm=35)] if target.any() else [])
        sampler=BalancedSampler({1:make_case(components),2:make_case(np.zeros_like(components))})
        rng=np.random.default_rng(12)
        for _ in range(100):
            _,_,kind=sampler.center(rng,(16,16),positive_probability=1.)
        self.assertTrue(30<sampler.counts['positive_10_20']<70)
        for _ in range(30):
            cid,center,kind=sampler.center(rng,(16,16),positive_probability=0.)
            case=sampler.cases[cid]
            self.assertFalse(extract_patch(case.target[center[0]],center[1:],(16,16)).any())
        self.assertGreater(sampler.counts['negative_tumor_free_patient'],0)

    def test_volume_resampling_and_tiled_reconstruction(self):
        from psib.learning.volume import resample_volume, volume_channels
        from psib.learning.inference import predict_volume
        from psib.learning.data import native_probability
        class Pointwise(torch.nn.Module):
            def forward(self,x):
                return x[:,0]
        rng=np.random.default_rng(4)
        ct=rng.normal(75,30,(3,11,13)).astype(np.float32)
        case=SimpleNamespace(ct=ct,liver=np.ones_like(ct,dtype=bool),
            target=np.zeros_like(ct,dtype=bool),ignore=np.zeros_like(ct,dtype=bool),
            meta=dict(spacing=[1.5,1.5,4.],center=75.,low=[0,0,0],high=[11,13,3],shape=[11,13,3]))
        volume=resample_volume(case,2.)
        self.assertEqual(volume.ct.shape,(6,11,13))
        probability=predict_volume(Pointwise(),volume,shape=(4,8,8))
        np.testing.assert_allclose(probability,1/(1+np.exp(-volume_channels(volume)[0])),rtol=1e-6)
        native=native_probability(probability,volume.meta)
        self.assertEqual(native.shape,(11,13,3))
        self.assertTrue(np.isfinite(native).all())
