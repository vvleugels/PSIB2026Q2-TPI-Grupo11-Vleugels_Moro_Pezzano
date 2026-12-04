import tempfile
import unittest
from pathlib import Path

import numpy as np

from psib.core.features import extract_texture_features
from psib.explore import glcm_classifier as gc
from psib.explore.glcm_features import (TEXTURE_NAMES, FeatureConfig, local_glcm_features, offsets_for,
                                        texture_image, window_pixels)


def _liver(shape=(40, 50)):
    liver = np.zeros(shape, bool)
    liver[5:35, 8:45] = True
    liver[15:20, 20:30] = False          # a hole: windows see irregular masks
    return liver


class LocalFeatureTests(unittest.TestCase):
    def test_matches_masked_glcm_on_window_and_liver(self):
        rng = np.random.default_rng(1)
        hu, liver = rng.normal(60, 40, (40, 50)), _liver()
        config = FeatureConfig(window_mm=7, distance_mm=1, min_pairs=1)
        result = local_glcm_features(hu, liver, (1.0, 1.0), config)
        image = texture_image(hu, liver, config, (1.0, 1.0))
        half = result.window_px[0] // 2
        for row, col in [(5, 8), (10, 10), (20, 30), (34, 44), (14, 25), (25, 25)]:
            roi = np.zeros_like(liver)
            roi[max(row - half, 0):row + half + 1, max(col - half, 0):col + half + 1] = True
            reference = extract_texture_features(image, roi & liver, levels=16)
            for name in TEXTURE_NAMES:
                self.assertAlmostEqual(result.features[name][row, col], reference[name], places=9, msg=name)
            window = (roi & liver)
            self.assertAlmostEqual(result.features["local_mean_hu"][row, col],
                                   np.clip(hu, -100, 250)[window].mean(), places=9)

    def test_synthetic_textures(self):
        liver = np.ones((30, 30), bool)
        flat = local_glcm_features(np.full((30, 30), 60.0), liver, (1, 1), FeatureConfig(window_mm=5, min_pairs=1))
        self.assertAlmostEqual(flat.features["energy"][15, 15], 1.0)
        self.assertAlmostEqual(flat.features["contrast"][15, 15], 0.0)
        checker = np.where((np.indices((30, 30)).sum(axis=0) % 2) == 0, -40.0, 100.0)
        texture = local_glcm_features(checker, liver, (1, 1), FeatureConfig(window_mm=5, min_pairs=1))
        self.assertGreater(texture.features["contrast"][15, 15], 50)

    def test_physical_window_and_abstention(self):
        self.assertEqual(window_pixels(10.0, (0.7, 0.7)), (15, 15))
        self.assertEqual(window_pixels(10.0, (2.0, 2.0)), (5, 5))
        self.assertEqual(offsets_for(1), [(0, 1), (1, 1), (1, 0), (1, -1)])
        liver = np.zeros((30, 30), bool)
        liver[10:20, 10:20] = True
        liver[2, 2] = True                         # isolated pixel: no pairs, abstains
        result = local_glcm_features(np.random.default_rng(0).normal(60, 20, (30, 30)), liver, (1, 1),
                                     FeatureConfig(window_mm=5, min_pairs=10))
        self.assertFalse(result.valid[2, 2])
        self.assertTrue(result.valid[15, 15])
        self.assertFalse(result.valid[~liver].any())


class LesionAndScoreTests(unittest.TestCase):
    def test_target_and_ignore_by_axial_feret(self):
        labels = np.zeros((40, 40, 6), np.uint8)
        labels[...] = 1
        labels[5:25, 5:25, 1:4] = 2               # 20 px wide → eligible at 1 mm
        labels[30:34, 30:34, 2] = 2               # 4 px → ignored
        masks = gc.lesion_masks(labels, (1.0, 1.0, 1.0))
        self.assertEqual(sorted(l["eligible"] for l in masks.lesions), [False, True])
        self.assertTrue(masks.target[10, 10, 2] and not masks.ignore[10, 10, 2])
        self.assertTrue(masks.ignore[31, 31, 2] and not masks.target[31, 31, 2])

    def test_scoped_scores(self):
        empty = np.zeros((10, 10), bool)
        self.assertEqual(gc.scoped_scores(empty, empty, empty)["dice"], 1.0)
        prediction = empty.copy()
        prediction[0, 0] = True
        self.assertEqual(gc.scoped_scores(prediction, empty, empty)["dice"], 0.0)
        ignore = empty.copy()
        ignore[0, 0] = True                       # prediction on an ignored small lesion: not counted
        self.assertEqual(gc.scoped_scores(prediction, empty, ignore)["dice"], 1.0)
        target = empty.copy()
        target[5:7, 5:7] = True
        both = prediction | target
        score = gc.scoped_scores(both, target, empty)
        self.assertAlmostEqual(score["dice"], 8 / 9)
        self.assertEqual((score["recall"], score["fp"]), (1.0, 1))


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.liver = np.zeros((40, 40), bool)
        self.liver[2:38, 2:38] = True
        self.baseline = np.zeros((40, 40), bool)
        self.baseline[10:15, 10:15] = True
        self.valid = self.liver.copy()

    def test_baseline_survives_and_touching_or_disjoint_additions(self):
        probability = np.zeros((40, 40))
        probability[10:15, 15:20] = 0.9           # touches the baseline: extension
        probability[25:31, 25:31] = 0.9           # disjoint: new lesion
        probability[0:2, 0:2] = 0.9               # outside the liver: never added
        fused = gc.fuse(self.baseline, probability, self.liver, self.valid, (1, 1),
                        gc.FusionConfig(threshold=0.5, min_area_mm2=4))
        self.assertTrue((fused["mask"] >= self.baseline).all())
        self.assertTrue(fused["mask"][12, 17] and fused["mask"][28, 28])
        self.assertFalse(fused["mask"][0, 0])

    def test_no_addition_reproduces_baseline_and_invalid_abstains(self):
        low = np.full((40, 40), 0.1)
        fused = gc.fuse(self.baseline, low, self.liver, self.valid, (1, 1), gc.FusionConfig(threshold=0.5))
        np.testing.assert_array_equal(fused["mask"], self.baseline)
        high = np.full((40, 40), 0.9)
        fused = gc.fuse(self.baseline, high, self.liver, np.zeros_like(self.valid), (1, 1), gc.FusionConfig())
        np.testing.assert_array_equal(fused["mask"], self.baseline)

    def test_small_additions_are_cleaned_but_baseline_is_not(self):
        tiny_baseline = np.zeros((40, 40), bool)
        tiny_baseline[30, 5] = True               # 1 px baseline detection stays
        probability = np.zeros((40, 40))
        probability[20, 20] = 0.9                 # 1 px addition is dropped
        fused = gc.fuse(tiny_baseline, probability, self.liver, self.valid, (1, 1),
                        gc.FusionConfig(threshold=0.5, min_area_mm2=4))
        self.assertTrue(fused["mask"][30, 5])
        self.assertFalse(fused["mask"][20, 20])


class ModelAndBundleTests(unittest.TestCase):
    def test_model_round_trip_and_bundle_hash(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(0, 1, (200, 2)), rng.normal(2, 1, (200, 2))])
        y = np.r_[np.zeros(200), np.ones(200)]
        model = gc.LinearModel.fit(X, y, ("a", "b"), C=1.0)
        again = gc.LinearModel.from_dict(model.to_dict())
        np.testing.assert_allclose(model.probability(X), again.probability(X))
        self.assertGreater(model.probability(np.array([[3.0, 3.0]]))[0], 0.9)
        with tempfile.TemporaryDirectory() as directory:
            path = gc.save_bundle(Path(directory) / "b.json", {"model": model.to_dict()})
            self.assertEqual(gc.load_bundle(path)["model"], model.to_dict())
            data = path.read_text(encoding="utf-8").replace(str(model.intercept), str(model.intercept + 1))
            path.write_text(data, encoding="utf-8")
            with self.assertRaises(ValueError):
                gc.load_bundle(path)

    def test_hybrid_predictor_keeps_baseline_pixels(self):
        import yaml
        from psib.core.config import load_config
        from psib.final.pipeline import predict_slice
        cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
        baseline_config = {"preprocessing": cfg["preprocessing"], "segmentation": cfg["segmentation"]}
        rng = np.random.default_rng(3)
        hu = rng.normal(100, 15, (64, 64))
        hu[20:35, 20:35] -= 60
        liver = np.zeros((64, 64), bool)
        liver[5:60, 5:60] = True
        model = gc.LinearModel(("hu",), np.array([60.0]), np.array([30.0]), np.array([-3.0]), 0.0)
        bundle = {"baseline_config": baseline_config, "feature_config": FeatureConfig(window_mm=5).to_dict(),
                  "model": model.to_dict(), "fusion": gc.FusionConfig(threshold=0.99).to_dict()}
        result = gc.predict_hybrid(hu, liver, (1.0, 1.0), bundle)
        baseline = predict_slice(hu, liver, baseline_config)
        np.testing.assert_array_equal(result["baseline"], baseline)
        self.assertTrue((result["mask"] >= baseline).all())
        self.assertTrue(yaml.safe_dump(bundle))


class RefineTests(unittest.TestCase):
    def setUp(self):
        self.baseline = np.zeros((30, 30), bool)
        self.baseline[2:6, 2:6] = True            # component 1: on a tumour
        self.baseline[20:24, 20:24] = True        # component 2: false positive
        self.labels, self.count = gc.baseline_components(self.baseline)

    def test_removes_whole_components_and_adds_only_additions(self):
        additions = np.zeros((30, 30), bool)
        additions[10:12, 10:12] = True
        keep = np.array([0.9, 0.1])
        result = gc.refine(self.baseline, self.labels, keep, 0.3, additions)
        self.assertTrue(result["mask"][3, 3] and not result["mask"][21, 21] and result["mask"][11, 11])
        self.assertFalse((result["mask"] & ~(self.baseline | additions)).any())
        np.testing.assert_array_equal(result["rejected"], self.labels == 2)

    def test_threshold_zero_is_the_baseline(self):
        result = gc.refine(self.baseline, self.labels, np.array([0.01, 0.0]), 0.0)
        np.testing.assert_array_equal(result["mask"], self.baseline)

    def test_component_labels_ignore_small_lesions(self):
        target = np.zeros((30, 30), bool)
        target[2:6, 2:6] = True
        ignore = np.zeros((30, 30), bool)
        ignore[20:24, 20:23] = True               # FP component mostly on an ignored small lesion
        np.testing.assert_array_equal(gc.component_labels(self.labels, self.count, target, ignore), [1, -1])
        np.testing.assert_array_equal(gc.component_labels(self.labels, self.count, target, ignore & False), [1, 0])

    def test_component_features_shape_and_support(self):
        rng = np.random.default_rng(0)
        liver = np.ones((30, 30), bool)
        features = local_glcm_features(rng.normal(60, 20, (30, 30)), liver, (1, 1), FeatureConfig(window_mm=5))
        rows = gc.component_features(self.labels, self.count, features.features, (1, 1),
                                     [self.baseline, None])
        self.assertEqual(rows.shape, (2, len(gc.COMPONENT_FEATURES)))
        support = rows[:, gc.COMPONENT_FEATURES.index("support_3d")]
        np.testing.assert_allclose(support, [1.0, 1.0])

    def test_relative_hu_maps_and_dev_ids(self):
        hu = np.random.default_rng(2).normal(80, 25, (30, 30))
        liver = np.zeros((30, 30), bool)
        liver[5:25, 5:25] = True
        features = local_glcm_features(hu, liver, (1, 1), FeatureConfig(window_mm=5))
        clipped = np.clip(hu, -100, 250)
        np.testing.assert_allclose(features.features["hu_rel"][liver], clipped[liver] - np.median(clipped[liver]))
        self.assertAlmostEqual(features.features["border_mm"][5, 15], 1.0)
        import json
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "dataset.json").write_text(json.dumps(
                {"development": {"tumourCases": [9, 3], "controlCases": [105]}}), encoding="utf-8")
            self.assertEqual(gc.dev_ids(Path(directory)), (3, 9, 105))
            self.assertEqual(gc.dev_ids(Path(directory) / "missing"), gc.DEV_IDS)

    def _component_bundle(self, intercept, variant="reject"):
        n = len(gc.COMPONENT_FEATURES)
        model = gc.LinearModel(gc.COMPONENT_FEATURES, np.zeros(n), np.ones(n), np.zeros(n), intercept)
        return {"variant": variant, "feature_config": FeatureConfig(window_mm=5).to_dict(),
                "component_model": {"model": model.to_dict(), "fill": [0.0] * n, "reject_threshold": 0.5}}

    def test_predict_with_context_variants(self):
        hu = np.random.default_rng(4).normal(80, 20, (30, 30))
        liver = np.ones((30, 30), bool)
        reject_all = gc.predict_with_context(hu, liver, (1, 1), self._component_bundle(-10.0), self.baseline,
                                             [None, self.baseline])
        self.assertFalse(reject_all["mask"].any())
        np.testing.assert_array_equal(reject_all["rejected"], self.baseline)
        keep_all = gc.predict_with_context(hu, liver, (1, 1), self._component_bundle(10.0), self.baseline)
        np.testing.assert_array_equal(keep_all["mask"], self.baseline)
        same = gc.predict_with_context(hu, liver, (1, 1), {"variant": "baseline"}, self.baseline)
        np.testing.assert_array_equal(same["mask"], self.baseline)
        empty = gc.predict_with_context(hu, liver, (1, 1), self._component_bundle(-10.0), self.baseline & False)
        self.assertFalse(empty["mask"].any())


class FoldTests(unittest.TestCase):
    def test_leave_one_patient_out(self):
        from sklearn.model_selection import LeaveOneGroupOut
        groups = np.repeat(gc.DEV_IDS, 3)
        for train, test in LeaveOneGroupOut().split(groups, groups=groups):
            self.assertEqual(len(set(groups[test])), 1)
            self.assertNotIn(groups[test][0], set(groups[train]))


if __name__ == "__main__":
    unittest.main()
