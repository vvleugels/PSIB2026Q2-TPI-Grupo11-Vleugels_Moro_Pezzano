import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/explore'))
from run_patient_fold import validate_fold,make_model


class FoldRunnerTests(unittest.TestCase):
    def test_overlapping_or_missing_patients_rejected(self):
        records={i:{'ct_sha256':str(i)} for i in range(3)}
        validate_fold(dict(training_ids=[0],validation_ids=[1],evaluation_ids=[2]),records)
        for fold in (dict(training_ids=[0],validation_ids=[0],evaluation_ids=[2]),
                     dict(training_ids=[0],validation_ids=[1],evaluation_ids=[3])):
            with self.assertRaises(ValueError):validate_fold(fold,records)
        records[2]['ct_sha256']='0'
        with self.assertRaises(ValueError):
            validate_fold(dict(training_ids=[0],validation_ids=[1],evaluation_ids=[2]),records)

    def test_model_family_matches_configuration(self):
        import torch
        torch.set_num_threads(2)
        for recipe in ('baseline','corrected','3d'):
            model=make_model(dict(recipe=recipe,width=4,pool_z=[1,2,2]))
            shape=(1,3,4,16,16) if recipe=='3d' else (1,5,16,16)
            self.assertEqual(tuple(model(torch.zeros(shape)).shape),(1,)+shape[2:])
