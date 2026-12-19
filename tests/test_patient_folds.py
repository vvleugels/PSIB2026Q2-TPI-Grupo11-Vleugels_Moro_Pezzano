import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from psib.learning.folds import make_folds


def cohort():
    return [dict(case_id=i, ct_sha256=str(i), eligible_volume_ml=0 if i<12 else i) for i in range(131)]


class PatientFoldTests(unittest.TestCase):
    def test_nested_patient_partition_and_balance(self):
        result = make_folds(cohort())
        assert result == make_folds(cohort())
        tested = []
        for fold in result['folds']:
            train, val, evaluation = (set(fold[k]) for k in ('training_ids','validation_ids','evaluation_ids'))
            assert len(train) in (83,84) and len(val)==21 and len(evaluation) in (26,27)
            assert not (train & val or train & evaluation or val & evaluation)
            assert train | val | evaluation == set(range(131))
            assert 2 <= len(evaluation & set(range(12))) <= 3
            tested.extend(evaluation)
        assert sorted(tested)==list(range(131))
    
    
    def test_duplicate_identity_rejected(self):
        records=cohort(); records[-1]['ct_sha256']=records[0]['ct_sha256']
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            make_folds(records)
    
    
    def test_invalid_validation_size(self):
        with self.assertRaisesRegex(ValueError, 'Validation'):
            make_folds(cohort(), validation_count=110)
