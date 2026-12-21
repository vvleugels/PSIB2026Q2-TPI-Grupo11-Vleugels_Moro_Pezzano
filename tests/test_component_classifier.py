"""Wavelet features and the component classifier applied by the final flow."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from psib.core.component_classifier import (BASE_NAMES, component_data, effective_baseline, fit_model)
from psib.core.config import load_config
from psib.core.glcm_features import FeatureConfig
from psib.core.wavelet_features import WAVELET_NAMES, haar_features
from psib.final.pipeline import ensure_final_config, predict_slice
from psib_gui import forms

ROOT = Path(__file__).resolve().parents[1]
SPACING = (1.0, 1.0, 1.0)
CONFIG = FeatureConfig(window_mm=11.0)
CFG = {"preprocessing": {"hu_window": {"enabled": True, "center": 30, "width": 150},
                         "denoising": {"method": "gaussian", "gaussian_sigma": 1.0},
                         "enhancement": {"method": "none"}},
       "segmentation": {"method": "otsu", "direction": "lower", "opening": True, "closing": True,
                        "fill_holes": True, "footprint": "disk", "radius": 2, "min_area": 50}}


def phantom():
    """Two dark blobs in a brighter liver: a flat one and a striped one."""
    rng = np.random.default_rng(0)
    hu = rng.normal(90, 3, (96, 96))
    liver = np.zeros((96, 96), bool)
    liver[6:90, 6:90] = True
    hu[20:40, 20:40] = 20
    hu[56:76, 56:76] = 10 + 20 * (np.arange(20) % 2)[:, None]
    return hu, liver


class WaveletFeatureTests(unittest.TestCase):
    def test_constant_image_has_no_detail_energy(self):
        maps = haar_features(np.full((48, 48), 50.0), np.ones((48, 48), bool), SPACING, CONFIG)
        self.assertEqual(set(maps), set(WAVELET_NAMES))
        for values in maps.values():
            np.testing.assert_allclose(values, 0, atol=1e-12)

    def test_stripes_respond_only_in_their_orientation(self):
        rows = 30 + 40 * np.sin(np.arange(64))[:, None] * np.ones((1, 64))
        liver = np.ones((64, 64), bool)
        for image, active, silent in ((rows, "horizontal", "vertical"), (rows.T, "vertical", "horizontal")):
            maps = haar_features(image, liver, SPACING, CONFIG)
            for level in (1, 2):
                self.assertGreater(maps[f"haar_{active}_level{level}"][32, 32], 1e-3)
                self.assertLess(maps[f"haar_{silent}_level{level}"][32, 32], 1e-9)

    def test_tissue_outside_the_liver_has_no_influence(self):
        hu, liver = phantom()
        changed = np.where(liver, hu, -900)
        first, second = (haar_features(h, liver, SPACING, CONFIG) for h in (hu, changed))
        for name in WAVELET_NAMES:
            np.testing.assert_allclose(first[name], second[name])
            self.assertTrue(np.isnan(first[name][~liver]).all())


class ComponentClassifierTests(unittest.TestCase):
    def bundle(self, method, folder):
        """Model that keeps the flat blob and rejects the striped one."""
        hu, liver = phantom()
        labels, X = component_data(hu, liver, SPACING, predict_slice(hu, liver, CFG), CONFIG)
        self.assertEqual(X.shape, (2, len(BASE_NAMES) + len(WAVELET_NAMES)))
        y = np.array([1, 0]) if labels[30, 30] == 1 else np.array([0, 1])
        path = Path(folder) / f"{method}.json"
        path.write_text(json.dumps({"schema": 1, "method": method, "feature_config": CONFIG.to_dict(),
                                    "baseline_config": CFG, **fit_model(X, y, method)}), encoding="utf-8")
        return path

    def test_final_flow_keeps_and_rejects_whole_components(self):
        hu, liver = phantom()
        baseline = predict_slice(hu, liver, CFG)
        with tempfile.TemporaryDirectory() as folder:
            for method in ("glcm", "glcm_wavelets"):
                cfg = {**CFG, "classification": {"method": method, "model_path": str(self.bundle(method, folder))}}
                mask = predict_slice(hu, liver, cfg, spacing=SPACING)
                np.testing.assert_array_equal(mask[:48, :48], baseline[:48, :48])
                self.assertFalse(mask[48:, 48:].any())

    def test_only_settings_that_change_the_mask_matter(self):
        extra = {"preprocessing": {**CFG["preprocessing"], "enhancement": {
                     "method": "none", "contrast": 1.0, "clahe_clip_limit": 0.1, "clahe_kernel_size": 5}},
                 "segmentation": {**CFG["segmentation"], "k": 2.0, "threshold": 0.3}}
        self.assertEqual(effective_baseline(CFG), effective_baseline(extra))
        for section, key, value in (("segmentation", "min_area", 80), ("segmentation", "opening", False)):
            self.assertNotEqual(effective_baseline(CFG),
                                effective_baseline({**CFG, section: {**CFG[section], key: value}}))
        for part, values in (("hu_window", {"width": 200}), ("denoising", {"gaussian_sigma": 2.0}),
                             ("enhancement", {"method": "clahe"}), ("enhancement", {"contrast": 1.2})):
            pre = {**CFG["preprocessing"], part: {**CFG["preprocessing"][part], **values}}
            self.assertNotEqual(effective_baseline(CFG), effective_baseline({**CFG, "preprocessing": pre}))

    def test_model_trained_with_other_settings_is_rejected(self):
        hu, liver = phantom()
        with tempfile.TemporaryDirectory() as folder:
            cfg = {"preprocessing": CFG["preprocessing"], "segmentation": {**CFG["segmentation"], "min_area": 80},
                   "classification": {"method": "glcm", "model_path": str(self.bundle("glcm", folder))}}
            with self.assertRaisesRegex(ValueError, "otra configuración"):
                predict_slice(hu, liver, cfg, spacing=SPACING)

    def test_saved_configuration_can_move_to_another_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            model = self.bundle("glcm_wavelets", folder)
            cfg = {**CFG, "classification": {"method": "glcm_wavelets", "model_path": str(model)}}
            first, second = Path(folder) / "a", Path(folder) / "b"
            final = Path(folder) / "config.yaml"
            final.write_text("data_dir: data\noutput_dir: results\n", encoding="utf-8")
            saved = forms.save_lab_config(cfg, first / "mine.yaml", final_config=final)
            model.unlink()
            first.rename(second)
            loaded = load_config(second / saved.name)
            self.assertEqual(Path(loaded["classification"]["model_path"]), (second / "mine.model.json").resolve())
            hu, liver = phantom()
            self.assertTrue(predict_slice(hu, liver, loaded, spacing=SPACING).any())
            again = forms.save_lab_config(loaded, second / "mine.yaml", final_config=final)   # overwrite itself
            self.assertTrue(Path(load_config(again)["classification"]["model_path"]).is_file())

    def test_shipped_configuration_runs_in_the_final_flow(self):
        cfg = load_config(ROOT / "config" / "explore" / "mejor Dice.yaml")
        ensure_final_config(cfg)
        self.assertEqual(cfg["classification"]["method"], "glcm_wavelets")
        hu, liver = phantom()
        baseline = predict_slice(hu, liver, {**cfg, "classification": {}})
        self.assertFalse((predict_slice(hu, liver, cfg, spacing=SPACING) & ~baseline).any())


if __name__ == "__main__":
    unittest.main()
