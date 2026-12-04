"""Regressions and small end-to-end workflow checks; no real patient data required."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np

from psib.explore import glcm_classifier as gc
from psib.explore.glcm_features import FeatureConfig, local_glcm_features, physical_offsets
from psib.explore.glcm_evaluation import validate_test_ids, paired_summary

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("glcm_cli_test", ROOT / "scripts/explore/glcm_classifier.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class RegressionTests(unittest.TestCase):
    def test_empty_pair_directions_abstain_without_crashing(self):
        for points in ([(8, 8)], [(r, 8) for r in range(4, 12)]):
            mask = np.zeros((16, 16), bool)
            for r, c in points:
                mask[r, c] = True
            result = local_glcm_features(np.full(mask.shape, 60.), mask, (1., 1.), FeatureConfig(min_pairs=10000))
            self.assertFalse(result.valid.any())

    def test_per_lesion_sampling_includes_interior_lesions_and_ends(self):
        target = np.zeros((8, 8, 201), bool)
        target[1:3, 1:3, 0] = True
        target[1:3, 1:3, 99:102] = True
        target[1:3, 1:3, 200] = True
        picks = cli.select_target_slices(target)
        self.assertTrue({0, 99, 100, 101, 200} <= set(picks))

    def test_axial_cutoff_exactly_ten_and_end_slices(self):
        labels = np.ones((30, 30, 5), np.uint8)
        labels[2:13, 2, 2] = 2  # voxel-center length exactly 10 mm
        labels[7, 2, 1:4] = 2
        labels[20:30, 20, 2] = 2  # 9 mm
        masks = gc.lesion_masks(labels, (1, 1, 1))
        self.assertTrue(masks.target[7, 2, 1])
        self.assertTrue(masks.ignore[22, 20, 2])

    def test_physical_offsets_use_each_axis(self):
        self.assertIn((0, 4), physical_offsets(2, (1., .5)))
        self.assertIn((2, 0), physical_offsets(2, (1., .5)))

    def test_no_prediction_diameter_filter(self):
        mask = np.ones((20, 20), bool)
        prob = np.zeros(mask.shape)
        prob[5:10, 5:10] = .99  # diagonal <10mm but area passes ordinary cleanup
        result = gc.fuse(np.zeros_like(mask), prob, mask, mask, (1, 1), gc.FusionConfig(min_area_mm2=20))
        self.assertEqual(result['mask'].sum(), 25)

    def test_disjoint_test_patients_required(self):
        with self.assertRaisesRegex(ValueError, 'overlap'):
            validate_test_ids([3, 400], [3, 9])


class WorkflowTest(unittest.TestCase):
    def make_data(self, root):
        rng = np.random.default_rng(4)
        for folder in ('imagesTr', 'labelsTr'):
            (root / folder).mkdir(parents=True)
        for case in (1, 2, 1001):
            shape = (40, 40, 3)
            labels = np.zeros(shape, np.uint8)
            labels[2:38, 2:38, :] = 1
            labels[10:25, 10:25, :] = 2
            labels[31:34, 31:34, 1] = 2
            hu = rng.normal(65, 8, shape).astype(np.float32)
            hu[labels == 2] -= 35
            for folder, values in (('imagesTr', hu), ('labelsTr', labels)):
                nib.save(nib.Nifti1Image(values, np.eye(4)), root / folder / f'liver_{case}.nii.gz')

    def test_manifest_cache_develop_freeze_local_and_heldout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'data'
            self.make_data(data)
            with patch.object(cli, 'OUTPUT', root / 'results'), patch.object(gc, 'DEV_IDS', (1, 2)), \
                 patch.object(cli, 'WINDOWS_MM', (7.,)), patch.object(cli, 'C_VALUES', (.1,)), \
                 patch.object(cli, 'THRESHOLDS', (.8,)), patch.object(cli, 'CLEANUPS', ((0., 0.),)):
                cli.build_manifest('trial', data)
                manifest = cli.load_manifest('trial')
                patient = manifest['patients'][0]
                args = ('trial', patient, str(data), 7., manifest['baseline_config'])
                cache = Path(cli.extract_patient(*args))
                old = cli.load_cache(cache)['fingerprint'].item()
                modified = json.loads(json.dumps(manifest['baseline_config']))
                modified['segmentation']['min_area'] += 1
                cli.extract_patient(*args[:-1], modified)
                self.assertNotEqual(old, cli.load_cache(cache)['fingerprint'].item())
                cli.extract_patient(*args)
                self.assertEqual(old, cli.load_cache(cache)['fingerprint'].item())
                with patch.object(cli, 'iter_pilot', side_effect=AssertionError('cache should be reused')):
                    cli.extract_patient(*args)
                cli.audit('trial')
                cli.develop('trial', 1)
                bundle_path = cli.freeze('trial')
                bundle = gc.load_bundle(bundle_path)
                self.assertEqual(bundle['training_ids'], [1, 2])
                local = cli.local_volumes('trial', cases=[1])
                fold = gc.load_bundle(local / 'case_001' / 'fold_bundle.json')
                self.assertNotIn(1, fold['training_ids'])
                output = root / 'test'
                report = cli.test_volumes(bundle_path, data, output, cases=[1001])
                self.assertEqual(report['patients'], 1)
                self.assertEqual(report['evaluation_kind'], 'held-out patients, frozen model')
                with np.load(output / 'case_1001' / 'masks.npz') as masks:   # closed: Windows can't delete open files
                    self.assertFalse(np.any(masks['baseline'] & ~masks['hybrid']))
                self.assertTrue((output / 'case_1001' / 'hybrid.nii.gz').exists())
                with self.assertRaisesRegex(ValueError, 'overlap'):
                    cli.test_volumes(bundle_path, data, root / 'bad_test', cases=[1])
                with self.assertRaisesRegex(ValueError, 'already exists'):
                    cli.freeze('trial')
                with self.assertRaisesRegex(ValueError, 'new --run-id'):
                    cli.build_manifest('trial', data)


if __name__ == '__main__':
    unittest.main()
