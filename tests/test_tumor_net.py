"""Leakage, geometry, ignored-label, and end-to-end checks for local training."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import nibabel as nib

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Optional PyTorch dependency not installed')
class TumorNetTests(unittest.TestCase):
    def test_final_test_split_uses_only_new_patients(self):
        sys.path.insert(0,str(ROOT/'scripts/explore'))
        from split_tumor_dataset import make_split
        manifest={'sources':{str(c):[{'sha256':str(c)}] for c in range(20)}}
        previous={'sources':{str(c):[{'sha256':str(c)}] for c in range(9)}}
        split=make_split(manifest,previous)
        self.assertEqual(len(split['training_ids']),12)
        self.assertEqual(len(split['validation_ids']),4)
        self.assertEqual(len(split['test_ids']),4)
        self.assertTrue(set(split['test_ids']).isdisjoint(range(9)))
        self.assertEqual(split,make_split(manifest,previous))
        with self.assertRaises(ValueError):
            make_split(previous,previous)

    def test_ignored_pixels_have_zero_gradient(self):
        import torch
        from psib.learning.unet import masked_loss
        logits=torch.zeros(1,8,8,requires_grad=True)
        target=torch.zeros_like(logits); target[:,2:4,2:4]=1
        valid=torch.ones_like(logits,dtype=torch.bool);valid[:,0:2]=False
        masked_loss(logits,target,valid).backward()
        self.assertTrue(torch.all(logits.grad[:,0:2]==0))
        self.assertTrue(torch.any(logits.grad[:,2:]!=0))

    def test_native_roundtrip_shape_and_bounds(self):
        from psib.learning.data import native_probability
        meta={'shape':[25,31,7],'low':[2,3,1],'high':[22,29,6]}
        p=native_probability(np.ones((5,10,13),np.float32),meta)
        self.assertEqual(p.shape,(25,31,7))
        self.assertTrue(np.all(p[2:22,3:29,1:6]==1))
        self.assertEqual(p[0].sum(),0)

    def test_synthetic_train_and_independent_evaluate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); data=root/'data';(data/'imagesTr').mkdir(parents=True);(data/'labelsTr').mkdir()
            for c in (1,2,3):
                rng=np.random.default_rng(c)
                hu=rng.normal(100,5,(32,32,8)).astype(np.float32)
                labels=np.ones(hu.shape,np.uint8);labels[8:24,8:24,2:6]=2
                if c==3:
                    labels[:]=1
                hu[labels==2]-=40
                for sub,arr in [('imagesTr',hu),('labelsTr',labels)]:
                    nib.save(nib.Nifti1Image(arr,np.diag([1.,1.,2.,1.])),data/sub/f'liver_{c}.nii.gz')
            script=str(ROOT/'scripts/explore/train_tumor_net.py');cache=root/'cache';run=root/'run'
            def call(*args,ok=True):
                result=subprocess.run([sys.executable,script,*map(str,args)],capture_output=True,text=True,cwd=ROOT)
                self.assertEqual(result.returncode==0,ok,msg=result.stdout+result.stderr)
                return result
            call('prepare','--data-dir',data,'--cache',cache)
            call('train','--cache',cache,'--output',run,'--train',1,'--val',1,'--epochs',1,ok=False)
            call('train','--cache',cache,'--output',run,'--train',1,'--val',2,'--epochs',1,
                 '--steps',2,'--batch',2,'--patch',32,'--width',4,'--threads',1)
            call('evaluate','--cache',cache,'--checkpoint',run/'best.pt','--cases',1,'--output',root/'bad',ok=False)
            call('evaluate','--cache',cache,'--checkpoint',run/'best.pt','--cases',3,'--output',root/'test','--threads',1)
            summary=json.loads((root/'test/summary.json').read_text())
            self.assertEqual(summary['evaluation'],'independent test')
            self.assertEqual(summary['patients'],[3])
            self.assertIsNone(summary['mean_coverage'])
            self.assertTrue((root/'test/case_003.nii.gz').exists())
            call('evaluate','--cache',cache,'--checkpoint',run/'best.pt','--cases',3,3,'--output',root/'duplicates',ok=False)
            calibration=subprocess.run([sys.executable,str(ROOT/'scripts/explore/calibrate_tumor_net.py'),
                '--cache',str(cache),'--checkpoint',str(run/'best.pt'),'--output',str(root/'calibration'),
                '--threads','1'],capture_output=True,text=True,cwd=ROOT)
            self.assertEqual(calibration.returncode,0,msg=calibration.stdout+calibration.stderr)
            self.assertTrue((root/'calibration/calibrated.pt').exists())
            # Permuting tumor vs healthy labels cannot change the input channels.
            from psib.learning.data import Case
            case=Case(cache/'case_001'); before=case.channels(3)
            case.target=np.zeros_like(case.target);case.ignore=np.ones_like(case.ignore)
            np.testing.assert_array_equal(before,case.channels(3))
            with open(data/'labelsTr/liver_3.nii.gz','ab') as stream:
                stream.write(b'changed')
            changed=call('evaluate','--cache',cache,'--checkpoint',run/'best.pt','--cases',3,
                         '--output',root/'stale',ok=False)
            self.assertIn('Source changed since preprocessing',changed.stderr)


if __name__=='__main__':
    unittest.main()
