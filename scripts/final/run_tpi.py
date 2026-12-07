"""Launch 2D selection and baseline segmentation with a timestamped run ID."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import yaml

from psib.core.config import load_config
from psib.core.data_io import list_cases
from scripts.final.run_segmentation import run_experiment
from scripts.final.select_slices_2d import select_2d


def run_tpi(config_path: str | Path = ROOT / "config.yaml", *, all_slices: bool = False) -> Path:
    """Use configured data, falling back to the local selected database.

    ``all_slices=True`` (``--all``) skips the selection: every case and every slice with
    reference liver, same as ``selection.scope: all`` in the config.
    """
    cfg = load_config(config_path)
    if all_slices:
        cfg.setdefault("selection", {})["scope"] = "all"
    configured = Path(cfg["data_dir"])
    fallback = ROOT / "data" / "Selected_database"
    if not list_cases(configured):
        if not list_cases(fallback):
            raise FileNotFoundError(
                f"No paired CT/mask cases found in configured data_dir ({configured}) "
                f"or fallback ({fallback}). Restore the data or update data_dir."
            )
        print(f"No paired cases found in {configured}; using fallback {fallback}.", flush=True)
        cfg["data_dir"] = str(fallback)
        # The fallback subset is small; cap the requested sample instead of failing selection.
        available = len(list_cases(fallback))
        selection = cfg.setdefault("selection", {})
        for key in (() if selection.get("scope") == "all" else ("n_cases", "candidate_pool_size")):
            if int(selection.get(key, available)) > available:
                print(f"WARNING: selection.{key}={selection[key]} exceeds the {available} fallback cases; "
                      f"using {available}.", flush=True)
                selection[key] = available
    print(f"Using data directory: {cfg['data_dir']}", flush=True)

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    destination = Path(cfg["_output_dir"]) / "segmentation" / run_id
    if destination.exists():
        raise FileExistsError(f"Run already exists: {destination}. Try again in the next second.")
    # Share one resolved config between both stages without editing the user's
    # YAML. Absolute data/output paths survive relocation to this temporary dir.
    effective = {key: value for key, value in cfg.items() if not key.startswith("_")}
    with tempfile.TemporaryDirectory(prefix="tpi-config-") as directory:
        path = Path(directory) / "config.yaml"
        path.write_text(yaml.safe_dump(effective), encoding="utf-8")
        print("Listing every liver slice (no selection)..." if cfg.get("selection", {}).get("scope") == "all"
              else "Selecting 2D slices...", flush=True)
        select_2d(path)
        print(f"Running baseline segmentation ({run_id})...", flush=True)
        result = run_experiment(path, run_id)
    print(f"TPI run completed. Results are in {result}.", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--all", action="store_true",
                        help="sin selección: todos los casos y todos los cortes con hígado")
    args = parser.parse_args()
    try:
        run_tpi(args.config, all_slices=args.all)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
