import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/explore'))
from report_patient_folds import collect
from psib.learning.data import file_hash


class ReportIntegrityTests(unittest.TestCase):
    def test_complete_results_require_matching_cohort_sources_and_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);case=root/'fold_0/case_001';case.mkdir(parents=True)
            cohort=dict(patients=[dict(case_id=1,ct_sha256='ct',label_sha256='label')],
                folds=[dict(fold=0,evaluation_ids=[1])])
            manifest=dict(fold=0,recipe='corrected',folds_sha256='split',ids=[1])
            (root/'fold_0/completed.json').write_text(json.dumps(dict(manifest=manifest)))
            (case/'metrics.json').write_text(json.dumps(dict(case_id=1,fold=0,recipe='corrected',dice_ge10mm=.5)))
            (case/'lesions.json').write_text('[]')
            receipt=dict(manifest=manifest,source_hashes=['ct','label'],
                artifacts={name:file_hash(case/name) for name in ('metrics.json','lesions.json')})
            (case/'receipt.json').write_text(json.dumps(receipt))
            patients,_=collect(root,cohort,'split','corrected')
            self.assertEqual(list(patients.index),[1])
            for split,recipe in [('other','corrected'),('split','baseline')]:
                with self.assertRaises(ValueError):collect(root,cohort,split,recipe)
            receipt['source_hashes']=['changed','label']
            (case/'receipt.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,'source identity'):
                collect(root,cohort,'split','corrected')
