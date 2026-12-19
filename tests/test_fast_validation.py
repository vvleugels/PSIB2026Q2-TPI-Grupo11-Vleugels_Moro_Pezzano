import unittest
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/explore'))
from validation_cache import threshold_scores
from psib.explore.glcm_classifier import scoped_scores
from psib.learning.selection import THRESHOLDS


class FastValidationTests(unittest.TestCase):
    def test_exact_count_parity_including_float32_threshold_boundaries(self):
        rng=np.random.default_rng(5)
        for dtype in (np.float32,np.float64):
            values=np.r_[rng.random(1000),THRESHOLDS,np.nextafter(np.array(THRESHOLDS,dtype=dtype),dtype(0))].astype(dtype)
            truth=rng.random(len(values))<.2
            fast=threshold_scores(values,truth,THRESHOLDS,2.3)
            for threshold,row in zip(THRESHOLDS,fast):
                old=scoped_scores(values>=threshold,truth,np.zeros_like(truth),2.3)
                self.assertEqual({k:v for k,v in row.items() if k!='threshold'},old)

    def test_empty_reference_and_empty_liver_conventions(self):
        for values in (np.array([],dtype=np.float32),np.array([.2,.8],dtype=np.float32)):
            truth=np.zeros(values.shape,dtype=bool)
            for row in threshold_scores(values,truth,THRESHOLDS,1):
                old=scoped_scores(values>=row['threshold'],truth,truth,1)
                self.assertEqual(row['dice'],old['dice']);self.assertTrue(np.isnan(row['recall']))
