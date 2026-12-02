import copy
import unittest

import numpy as np

from psib.explore.stages import StageEngine, slice_stages
from psib.final.pipeline import predict_slice


def synthetic_slice(seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:96, :96]
    liver = (yy - 48) ** 2 / 38 ** 2 + (xx - 48) ** 2 / 30 ** 2 <= 1
    tumor = (yy - 40) ** 2 + (xx - 52) ** 2 <= 9 ** 2
    hu = np.where(liver, 110.0, -80.0) + rng.normal(0, 12, liver.shape)
    hu[tumor] -= 55
    return hu.astype(np.float32), liver, tumor


FINAL_CFG = {
    "preprocessing": {"hu_window": {"enabled": True, "center": 30, "width": 150},
                      "denoising": {"method": "gaussian", "gaussian_sigma": 1.0},
                      "enhancement": {"method": "none", "contrast": 1.0}},
    "segmentation": {"method": "otsu", "direction": "lower", "opening": True, "closing": True,
                     "fill_holes": True, "footprint": "disk", "radius": 2, "min_area": 50},
}


class StageTests(unittest.TestCase):
    def test_stages_reproduce_the_final_prediction(self):
        hu, liver, tumor = synthetic_slice()
        stages = slice_stages(hu, liver, FINAL_CFG, reference=tumor)
        self.assertEqual([s.key for s in stages],
                         ["hu", "window", "denoise", "enhance", "edges", "threshold", "morphology", "result"])
        result = stages[-1]
        np.testing.assert_array_equal(result.mask, predict_slice(hu, liver, FINAL_CFG))
        self.assertGreater(result.info["dice"], 0.7)
        self.assertTrue(stages[4].info["skipped"])
        self.assertIsNotNone(stages[5].info["threshold"])

    def test_cache_recomputes_only_downstream_stages(self):
        hu, liver, _ = synthetic_slice(1)
        engine = StageEngine(hu, liver)
        engine.run(FINAL_CFG)
        self.assertEqual(engine.computed[0], "hu")
        engine.run(FINAL_CFG)
        self.assertEqual(engine.computed, [])
        cfg = copy.deepcopy(FINAL_CFG)
        cfg["preprocessing"]["enhancement"] = {"method": "clahe", "clahe_clip_limit": 0.1, "clahe_kernel_size": 5}
        engine.run(cfg)
        self.assertEqual(engine.computed, ["enhance", "edges", "threshold", "morphology", "result"])
        cfg["segmentation"]["min_area"] = 10
        engine.run(cfg)
        self.assertEqual(engine.computed, ["morphology", "result"])

    def test_laplacian_sharpening_feeds_the_threshold(self):
        hu, liver, _ = synthetic_slice(2)
        cfg = {**FINAL_CFG, "edge_analysis": {"operator": "laplace", "sharpen_alpha": 0.8}}
        stages = {s.key: s for s in slice_stages(hu, liver, cfg)}
        self.assertFalse(stages["edges"].info["skipped"])
        self.assertTrue(stages["edges"].info["sharpened"])
        self.assertFalse(np.array_equal(stages["threshold"].image, stages["enhance"].image))
        sobel = {**FINAL_CFG, "edge_analysis": {"operator": "sobel"}}
        stages = {s.key: s for s in slice_stages(hu, liver, sobel)}
        np.testing.assert_array_equal(stages["threshold"].image, stages["enhance"].image)

    def test_empty_liver_gives_empty_masks(self):
        hu, _, _ = synthetic_slice()
        stages = slice_stages(hu, np.zeros(hu.shape, bool), FINAL_CFG)
        self.assertIsNone(stages[5].info["threshold"])
        self.assertFalse(stages[-1].mask.any())

    def test_detector_branch(self):
        hu, liver, tumor = synthetic_slice(3)
        cfg = {**FINAL_CFG, "detection": {"enabled": True, "method": "hysteresis", "sigma_mm": 0.6,
                                           "high": 1.0, "low": 0.33, "min_area_mm2": 1.0,
                                           "background_sigma_mm": 10.0, "noise_floor_hu": 5.0}}
        stages = slice_stages(hu, liver, cfg, reference=tumor)
        self.assertEqual([s.key for s in stages], ["hu", "window", "detector", "result"])
        self.assertEqual(stages[-1].mask.shape, hu.shape)
        self.assertIn("dice", stages[-1].info)

    def test_invalid_edge_operator(self):
        hu, liver, _ = synthetic_slice()
        with self.assertRaises(ValueError):
            slice_stages(hu, liver, {**FINAL_CFG, "edge_analysis": {"operator": "canny"}})


if __name__ == "__main__":
    unittest.main()
