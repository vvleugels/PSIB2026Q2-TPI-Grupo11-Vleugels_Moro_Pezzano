"""Lab: run the compression, reconstruction or 3D analysis with an experimental detector.

The final scripts accept a ``predictor``; this launcher builds it from the lab's detectors
(hysteresis, watershed, local growth/contour/graph cut, hybrid) so the final code never
imports them. For the 2D run with a detector, use scripts/explore/run_segmentation_lab.py.

Examples:
  python scripts/explore/run_with_detector.py compression --config config/explore/preset_growth.yaml
  python scripts/explore/run_with_detector.py reconstruction --config mi_detector.yaml
  python scripts/explore/run_with_detector.py morphology3d --run-id <corrida_del_laboratorio> --configuration-id det_000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import yaml

from psib.core.config import load_config
from psib.core.segmentation import _validate_settings
from psib.explore.detection import validate_settings as validate_detection
from psib.explore.predictors import detector_predictor
from scripts.final import evaluate_morphology_3d, run_compression, run_reconstruction


def resolve_lab_configuration(run_dir: Path, configuration_id: str) -> tuple[str, dict]:
    """Like the final resolver, but also accepts detector and local-pipeline configurations."""
    configs = pd.read_csv(run_dir / "configurations.csv")
    if configs.empty or "configuration_id" not in configs:
        raise ValueError("La corrida no contiene configuraciones de segmentación.")
    if configuration_id == "best":
        if (run_dir / "folds.json").exists():
            raise ValueError("La validación anidada requiere un ID explícito; no tiene un ganador global.")
        if (run_dir / "best_configurations.csv").exists():
            best = pd.read_csv(run_dir / "best_configurations.csv")
            if "selection_metric" in best:
                return resolve_lab_configuration(run_dir, str(best.iloc[0].configuration_id))
        if "detector_settings" in configs and len(configs) > 1:
            raise ValueError("No hay ganador factible del detector; indique un ID explícito.")
        if len(configs) == 1:
            configuration_id = str(configs.iloc[0].configuration_id)
        else:
            return evaluate_morphology_3d.resolve_configuration(run_dir, "best")
    matched = configs.loc[configs.configuration_id.astype(str) == configuration_id]
    if matched.empty:
        raise ValueError(f"La configuración {configuration_id!r} no está en {run_dir / 'configurations.csv'}.")
    row = matched.iloc[0]
    if "pipeline_config" in row and pd.notna(row["pipeline_config"]):
        return configuration_id, {"pipeline_config": json.loads(row["pipeline_config"])}
    if "detector_settings" in row and pd.notna(row["detector_settings"]):
        return configuration_id, {"detection": validate_detection(json.loads(row["detector_settings"]))}
    settings = {key: row[key] for key in evaluate_morphology_3d.SEGMENTATION_COLUMNS
                if key in row and pd.notna(row[key])}
    return configuration_id, _validate_settings(settings)


def evaluate_3d(run_dir: Path, data_dir: Path, configuration_id: str = "best", **options) -> Path:
    """3D evaluation of a lab run (detector settings resolved and turned into a predictor)."""
    cid, settings = resolve_lab_configuration(run_dir, configuration_id)
    cfg = yaml.safe_load((run_dir / "effective_config.yaml").read_text(encoding="utf-8"))
    spec = ("psib.explore.predictors.settings_predictor", (settings, cfg))
    postprocess_3d = "detection" not in settings
    return evaluate_morphology_3d.evaluate(run_dir, data_dir, configuration_id=cid,
                                           resolved=(cid, settings, spec, postprocess_3d), **options)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=("compression", "reconstruction", "morphology3d"))
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--run-id", help="compression/reconstruction: id de salida; morphology3d: corrida 2D del laboratorio")
    parser.add_argument("--configuration-id", default="best")
    parser.add_argument("--cases", type=int, nargs="+", default=None)
    parser.add_argument("--output-name", default="morphology3d_prediction_lab")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    try:
        cfg = load_config(args.config.resolve())
        if args.task == "morphology3d":
            if not args.run_id or not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
                raise ValueError("morphology3d requiere --run-id de una corrida completada.")
            run_dir = Path(cfg["_output_dir"]) / "segmentation" / args.run_id
            section = cfg.get("morphology3d_prediction", {})
            evaluate_3d(run_dir, Path(cfg["data_dir"]), args.configuration_id,
                        min_component_voxels=int(section.get("min_component_voxels", 8)),
                        output_name=args.output_name, case_ids=args.cases,
                        min_iou=float(cfg.get("lesion_eval", {}).get("min_iou", 0.0)),
                        save_masks=False, workers=args.workers)
            return
        predictor = detector_predictor(cfg)
        module = run_compression if args.task == "compression" else run_reconstruction
        module.run_experiment(args.config.resolve(), args.run_id, predictor=predictor)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Error en el laboratorio ({args.task}): {exc}\n")


if __name__ == "__main__":
    main()
