import unittest
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/explore'))
from report_patient_folds import paired_interval


class FoldReportingTests(unittest.TestCase):
    def test_paired_changes_preserve_patient_pairing_and_missing_coverage(self):
        result=paired_interval([.2,.8,np.nan],[.3,.9,np.nan])
        self.assertEqual(result['n'],2)
        for key in ('mean','low','high'):self.assertAlmostEqual(result[key],.1)
        self.assertEqual(paired_interval([np.nan],[np.nan])['n'],0)

    def test_identical_models_have_zero_interval(self):
        result=paired_interval(np.arange(20),np.arange(20))
        for key in ('mean','low','high'):self.assertEqual(result[key],0.)
