"""No-display tests of the GUI logic: forms, presets, run configs, tools, rendering, task runner."""
import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from psib.core.config import load_config
from psib.explore.stages import slice_stages
from psib_gui import forms, render, results
from psib_gui.tasks import Task, TaskRunner

LAB = load_config(forms.LAB_CONFIG)


class FormTests(unittest.TestCase):
    def test_round_trip_keeps_the_configuration(self):
        form = forms.config_to_form(LAB)
        cfg = forms.form_to_config(LAB, form)
        for section in ("preprocessing", "segmentation", "edge_analysis"):
            self.assertEqual(cfg[section], LAB[section])
        self.assertFalse(cfg["detection"]["enabled"])

    def test_hidden_fields_are_not_written(self):
        form = forms.config_to_form(LAB)
        form["preprocessing.denoising.method"] = "bilateral"
        form["preprocessing.denoising.gaussian_sigma"] = "9"      # hidden now: must not be written
        form["preprocessing.denoising.bilateral_sigma_color"] = "0,1"
        cfg = forms.form_to_config(LAB, form)
        self.assertEqual(cfg["preprocessing"]["denoising"]["method"], "bilateral")
        self.assertEqual(cfg["preprocessing"]["denoising"]["bilateral_sigma_color"], 0.1)
        self.assertEqual(cfg["preprocessing"]["denoising"]["gaussian_sigma"], LAB["preprocessing"]["denoising"]["gaussian_sigma"])

    def test_invalid_number_names_the_field(self):
        form = forms.config_to_form(LAB)
        form["segmentation.min_area"] = "2.5"
        with self.assertRaisesRegex(ValueError, "Área mínima"):
            forms.form_to_config(LAB, form)

    def test_detector_section_only_has_the_chosen_detector_keys(self):
        form = forms.config_to_form(LAB)
        form.update({"detection.enabled": True, "detection.method": "local_growth", "detection.high": "2"})
        cfg = forms.form_to_config(LAB, form)
        self.assertEqual(set(cfg["detection"]), {"enabled", "method", "high", "refinement", "polarity", "context"})
        from psib.explore.local_segmentation import validate_settings
        validate_settings({k: v for k, v in cfg["detection"].items() if k != "enabled"})
        form["detection.method"] = "hybrid_size"
        hybrid = forms.form_to_config(LAB, form)["detection"]
        from psib.explore.hybrid_segmentation import validate_settings as validate_hybrid
        validate_hybrid({k: v for k, v in hybrid.items() if k != "enabled"})

    def test_differences(self):
        other = forms.deep_merge(LAB, {"segmentation": {"min_area": 10}})
        self.assertEqual(forms.config_differences(LAB, other), ["Área mínima (px): 50 → 10"])


class PresetTests(unittest.TestCase):
    def test_preset_copies_its_own_values(self):
        controls = json.loads((forms.PRESETS_DIR / "controls.json").read_text(encoding="utf-8"))
        name = next(n for n in controls if n != "default")
        merged = forms.merge_preset(controls, name)
        expected = controls[name].get("preprocessing", {}).get("denoising", {})
        for key, value in expected.items():
            self.assertEqual(merged["preprocessing"]["denoising"][key], value)
        self.assertNotIn("crop_margin", merged["preprocessing"])

    def test_every_listed_preset_applies_and_validates(self):
        for name in forms.list_presets():
            cfg = forms.apply_preset(LAB, name)
            forms.form_to_config(cfg, forms.config_to_form(cfg))
        final = forms.apply_preset(LAB, forms.FINAL_PRESET)
        self.assertFalse(final["detection"]["enabled"])
        for key, value in load_config(forms.FINAL_CONFIG)["segmentation"].items():
            self.assertEqual(final["segmentation"][key], value)

    def test_growth_preset_turns_the_local_detector_on(self):
        cfg = forms.apply_preset(LAB, "preset_growth")
        self.assertTrue(cfg["detection"]["enabled"])
        self.assertEqual(cfg["detection"]["method"], "local_growth")
        self.assertNotIn("sigma_mm", cfg["detection"])


class RunConfigTests(unittest.TestCase):
    def test_final_run_config_extends_and_overrides_the_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = forms.write_run_config(forms.FINAL_CONFIG, Path(directory) / "run.yaml",
                                          forms.selection_overrides(7, 4, 99, []))
            cfg = load_config(path)
            base = load_config(forms.FINAL_CONFIG)
        self.assertEqual(cfg["data_dir"], base["data_dir"])
        self.assertEqual(cfg["segmentation"], base["segmentation"])
        self.assertEqual((cfg["selection"]["n_cases"], cfg["selection"]["slices_per_case"],
                          cfg["selection"]["seed"]), (7, 4, 99))
        self.assertIsNone(cfg["selection"]["case_ids"])

    def test_whole_database_option_overrides_any_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            whole = load_config(forms.write_run_config(forms.FINAL_CONFIG, Path(directory) / "a.yaml",
                                                       forms.selection_overrides(7, 4, 99, [3], whole=True)))
            sample = load_config(forms.write_run_config(forms.FINAL_CONFIG, Path(directory) / "b.yaml",
                                                        forms.selection_overrides(7, 4, 99, [])))
        self.assertEqual(whole["selection"]["scope"], "all")
        self.assertEqual(sample["selection"]["scope"], "sample")
        lines = forms.run_plan_lines(whole, 7, 4, 99, [3], "config.yaml", whole=True, available=131)
        self.assertIn("131 casos", lines[0])

    def test_saved_lab_config_is_usable_by_the_final_flow(self):
        tested = forms.deep_merge(LAB, {"segmentation": {"min_area": 30}})
        with tempfile.TemporaryDirectory(dir=forms.ROOT / "config") as directory:
            path = forms.save_lab_config(tested, Path(directory) / "mine.yaml")
            cfg = load_config(path)
        self.assertEqual(cfg["segmentation"]["min_area"], 30)
        self.assertEqual(cfg["data_dir"], LAB["data_dir"])
        lines, warnings = forms.method_summary(cfg)
        self.assertEqual(warnings, [])
        self.assertTrue(any("Otsu" in line for line in lines))

    def test_selection_validation(self):
        self.assertEqual(forms.validate_selection("3", "5", "1", 10), (3, 5, 1))
        for bad in (("0", "5", "1"), ("3", "6", "1"), ("x", "5", "1"), ("11", "5", "1")):
            with self.assertRaises(ValueError):
                forms.validate_selection(*bad, available=10)

    def test_method_summary_flags_detectors(self):
        cfg = forms.deep_merge(LAB, {"detection": {"enabled": True}})
        _, warnings = forms.method_summary(cfg)
        self.assertTrue(any("detector" in w for w in warnings))


class ToolTests(unittest.TestCase):
    def test_every_tool_script_exists(self):
        for spec in forms.TOOLS:
            self.assertTrue((forms.ROOT / "scripts" / spec.script).is_file(), spec.script)

    def test_build_command(self):
        spec = next(s for s in forms.TOOLS if s.key == "lab2d")
        values = forms.tool_defaults(spec, datetime(2026, 1, 2, 3, 4, 5))
        self.assertEqual(values["ID de la corrida"], "lab-20260102-030405")
        values["Barrido de parámetros"] = True
        command = forms.build_tool_command(spec, values, Path("c.yaml"), "py")
        self.assertEqual(command[2:], ["--run-id", "lab-20260102-030405", "--sweep", "--config", "c.yaml"])
        detector = next(s for s in forms.TOOLS if s.key == "detector_tasks")
        command = forms.build_tool_command(detector, {"Análisis": "morphology3d", "ID (3D: corrida 2D del laboratorio)": "r1",
                                                      "Casos (3D, separados por espacio)": "3, 5"}, Path("c.yaml"), "py")
        self.assertEqual(command[2:], ["morphology3d", "--run-id", "r1", "--configuration-id", "best",
                                       "--cases", "3", "5", "--config", "c.yaml"])
        with self.assertRaisesRegex(ValueError, "Falta"):
            forms.build_tool_command(next(s for s in forms.TOOLS if s.key == "methods"), {}, Path("c.yaml"))


class RenderTests(unittest.TestCase):
    def test_stage_images(self):
        yy, xx = np.mgrid[:64, :64]
        liver = (yy - 32) ** 2 + (xx - 32) ** 2 < 25 ** 2
        tumor = (yy - 30) ** 2 + (xx - 34) ** 2 < 6 ** 2
        hu = np.where(liver, 110.0, -100.0) - 60 * tumor
        cfg = forms.deep_merge(LAB, {"edge_analysis": {"operator": "sobel"}})
        for stage in slice_stages(hu, liver, cfg, reference=tumor):
            rgb = render.stage_rgb(stage, liver, tumor)
            self.assertEqual(rgb.shape, (64, 64, 3))
            self.assertEqual(rgb.dtype, np.uint8)
        box = render.crop_box(liver, margin=2)
        self.assertEqual((box[0].start, box[0].stop), (6, 59))
        self.assertEqual(render.side_by_side(rgb[:10], rgb).shape, (64, 134, 3))


class ResultsTests(unittest.TestCase):
    def test_fmt_and_csv_preview(self):
        self.assertEqual(results.fmt(float("nan")), "—")
        self.assertEqual(results.fmt("0.4304", 3), "0.430")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.csv"
            path.write_text("a,b\n1,2\n", encoding="utf-8")
            self.assertGreater(results.csv_preview_image(path).width, 100)
            self.assertEqual(results.result_files(Path(directory)), [path])
            path.write_text("a,b\n1,0.22506234413965087\n2,x\n", encoding="utf-8")
            self.assertEqual(results.read_table(path, max_rows=1), (["a", "b"], [["1", "0.2251"]], 2))
            self.assertEqual(results.table_label(Path(directory) / "sub" / "configurations.csv", Path(directory)),
                             "Configuración (sub)")

    def test_catalog_groups_figures_by_case_and_slice(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ["summary.csv", "predictions/cfg_000/case_003_slice_120_none.png",
                     "predictions/cfg_000/case_003_slice_045_none.png", "predictions/cfg_001/case_003_slice_045_none.png",
                     "case_010_surface_3d.png", "comparison_3d.png", "figures/dice_vs_quality.png"]
            for name in names:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(b"x")
            catalog = results.result_catalog(root)
            self.assertEqual([label for label, _ in catalog.tables], ["Resumen"])
            self.assertEqual(catalog.groups(), [results.GENERAL, "Caso 003", "Caso 010"])
            self.assertEqual([entry.item for entry in catalog.items("Caso 003")],
                             ["corte 045", "corte 045 (cfg_001)", "corte 120"])
            self.assertEqual([entry.item for entry in catalog.items("Caso 010")], ["surface 3d"])
            self.assertEqual(len(catalog.items(results.GENERAL)), 2)


class TaskRunnerTests(unittest.TestCase):
    def test_streams_lines_and_exit_code(self):
        runner = TaskRunner()
        done = []
        self.assertTrue(runner.start(Task("t", "t", [sys.executable, "-c", "print('hola'); raise SystemExit(3)"],
                                          on_done=done.append)))
        self.assertFalse(runner.start(Task("u", "u", [sys.executable, "-c", "pass"])))
        events = runner.wait(30)
        self.assertIn(("line", "hola"), [(kind, value) for kind, _, value in events if kind == "line"])
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(events[-1][2], 3)
        self.assertFalse(runner.busy)


if __name__ == "__main__":
    unittest.main()
