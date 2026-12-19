"""Exercise native-volume training, resume, and excluded-patient evaluation together."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import nibabel as nib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from psib.learning.data import prepare_case,file_hash
from psib.core.data_io import _pairs
from psib.core.morphology3d import tumor_components_3d


class FastFoldEndToEndTests(unittest.TestCase):
    def test_3d_training_resume_and_native_outer_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir();cache=root/'cache';cache.mkdir()
            records=[]
            for cid in range(4):
                rng=np.random.default_rng(cid)
                ct=rng.normal(90,5,(32,32,12)).astype(np.float32)
                labels=np.ones(ct.shape,dtype=np.uint8)
                if cid in (0,2):labels[8:24,8:24,4:8]=2
                ct[labels==2]-=35
                affine=np.diag([1.,1.,2.,1.])
                nib.save(nib.Nifti1Image(ct,affine),data/f'volume-{cid}.nii.gz')
                nib.save(nib.Nifti1Image(labels,affine),data/f'segmentation-{cid}.nii.gz')
                pair=_pairs(data)[cid];sources=[dict(path=str(p),sha256=file_hash(p)) for p in pair]
                folder=cache/f'case_{cid:03d}';folder.mkdir()
                meta=prepare_case(cid,data,folder/'cache')
                (folder/'receipt.json').write_text(json.dumps(dict(sources=sources)))
                lesions,_=tumor_components_3d(labels,(1.,1.,2.),connectivity=26)
                records.append(dict(case_id=cid,ct_sha256=sources[0]['sha256'],label_sha256=sources[1]['sha256'],
                    shape=list(ct.shape),spacing=meta['spacing'],eligible_volume_ml=float((labels==2).sum())*.002,
                    lesions=[dict(component_id=r['component_id'],diameter_mm=r['max_axial_feret_mm'],reference_voxels=r['voxel_count']) for r in lesions]))
            folds=root/'folds.json';folds.write_text(json.dumps(dict(patients=records,
                folds=[dict(fold=0,training_ids=[0,1],validation_ids=[2],evaluation_ids=[3])])))
            def call(script,args,ok=True):
                result=subprocess.run([sys.executable,str(ROOT/'scripts/explore'/script),*map(str,args)],
                    cwd=ROOT,text=True,capture_output=True)
                self.assertEqual(result.returncode==0,ok,msg=result.stdout+result.stderr)
                return result
            run=root/'run'
            train=['--folds',folds,'--fold',0,'--recipe','3d','--data-dir',data,'--cache-root',cache,
                '--output',run,'--epochs',1,'--steps',2,'--batch',1,'--width',4,'--threads',1,'--device','cpu','--patch3d',8,16,16]
            call('run_patient_fold_fast.py',train)
            before=file_hash(run/'last.pt')
            call('run_patient_fold_fast.py',train+['--resume'])
            self.assertEqual(file_hash(run/'last.pt'),before)
            output=root/'evaluation'
            evaluate=['--checkpoint',run/'best.pt','--folds',folds,'--data-dir',data,'--cache-root',cache,
                '--output',output,'--threads',1]
            call('evaluate_patient_fold.py',evaluate)
            prediction=nib.load(output/'case_003/prediction.nii.gz')
            self.assertEqual(prediction.shape,(32,32,12))
            np.testing.assert_allclose(prediction.affine,np.diag([1,1,2,1]))
            receipt=json.loads((output/'case_003/receipt.json').read_text())
            self.assertEqual(receipt['manifest']['ids'],[3])
            call('evaluate_patient_fold.py',evaluate+['--resume'])
            with (output/'case_003/metrics.json').open('a') as stream:stream.write(' ')
            failed=call('evaluate_patient_fold.py',evaluate+['--resume'],ok=False)
            self.assertIn('artifact changed',failed.stderr)
