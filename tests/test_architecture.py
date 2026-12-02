"""The final flow must not depend on the lab: core/ and final/ never import explore/."""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Old module names that are aliases of exploratory modules.
EXPLORATORY_ALIASES = {"detection", "detection_validation", "local_segmentation", "local_pipeline",
                       "hybrid_segmentation", "lesion_eval", "edge_analysis", "visualization"}
EXPLORATORY_SCRIPTS = {"run_detection", "run_local_segmentation", "run_segmentation", "compare_filters",
                       "compare_methods", "select_cases", "explore_dataset", "evaluate_lesions",
                       "analyze_agreement", "plot_features", "preprocess_selected"}


def imported_modules(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("psib.explore"):
            yield node.value  # dotted names given to importlib


def is_exploratory(module: str) -> bool:
    parts = module.split(".")
    if parts[:2] in (["psib", "explore"], ["scripts", "explore"]):
        return True
    if parts[0] == "psib" and len(parts) == 2 and parts[1] in EXPLORATORY_ALIASES:
        return True
    return parts[0] == "scripts" and len(parts) == 2 and parts[1] in EXPLORATORY_SCRIPTS


class ArchitectureTests(unittest.TestCase):
    def test_core_and_final_do_not_import_the_lab(self):
        files = (list((ROOT / "src" / "psib" / "core").glob("*.py"))
                 + list((ROOT / "src" / "psib" / "final").glob("*.py"))
                 + list((ROOT / "scripts" / "final").glob("*.py")))
        self.assertGreater(len(files), 15)
        offenders = [f"{path.relative_to(ROOT)} -> {module}"
                     for path in files for module in imported_modules(path) if is_exploratory(module)]
        self.assertEqual(offenders, [], "El flujo final importa código del laboratorio")

    def test_old_module_names_still_resolve(self):
        import psib.data_io
        import psib.detection
        from psib.core import data_io
        from psib.explore import detection
        self.assertIs(psib.data_io, data_io)
        self.assertIs(psib.detection, detection)


if __name__ == "__main__":
    unittest.main()
