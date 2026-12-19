import unittest
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from psib.learning.inference import predict_patches, checkpoint_inference
from psib.learning.selection import select_threshold


class PixelModel(torch.nn.Module):
    def forward(self,x):
        return x[:,0]


class PatchInferenceTests(unittest.TestCase):
    def test_reconstructs_pointwise_probabilities_at_edges_and_small_shapes(self):
        rng=np.random.default_rng(13)
        for shape in ((2,9,13),(2,39,57),(2,32,32)):
            ct=rng.normal(size=shape).astype(np.float32)
            case=SimpleNamespace(ct=ct,liver_z=np.array([0]),channels=lambda z:ct[z][None])
            for overlap in (0.,.5,.75):
                output=predict_patches(PixelModel(),case,size=32,batch=3,overlap=overlap)
                np.testing.assert_allclose(output[0],1/(1+np.exp(-ct[0])),rtol=1e-6)
                self.assertFalse(output[1].any())
                self.assertTrue(np.isfinite(output).all())

    def test_nonfinite_output_rejected(self):
        ct=np.full((1,17,21),np.nan,dtype=np.float32)
        case=SimpleNamespace(ct=ct,liver_z=[0],channels=lambda z:ct[z][None])
        with self.assertRaisesRegex(ValueError,'Nonfinite'):
            predict_patches(PixelModel(),case,size=32)

    def test_legacy_checkpoints_keep_original_inference(self):
        self.assertEqual(checkpoint_inference({}),{'mode':'whole'})

    def test_selection_uses_patient_mean_and_coverage_floor(self):
        frame=pd.DataFrame(dict(threshold=[.3,.3,.8,.8],dice=[.6,.6,.9,.4],recall=[.9,.8,.7,.3]))
        self.assertEqual(select_threshold(frame)[0],.8)
        self.assertEqual(select_threshold(frame,.8)[0],.3)
        with self.assertRaises(ValueError):
            select_threshold(frame,.95)
