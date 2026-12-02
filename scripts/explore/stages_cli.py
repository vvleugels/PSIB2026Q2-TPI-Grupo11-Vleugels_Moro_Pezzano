"""Lab: save the stage strip (original → window → smoothing → … → result) of one slice as PNG.

Example:
  python scripts/explore/stages_cli.py --case 33 --slice 420 --config config/explore/lab.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from psib.core.config import load_config
from psib.core.data_io import iter_case_slices
from psib.explore.stages import slice_stages


def describe(stage) -> str:
    info = stage.info
    if stage.key == "threshold" and info.get("threshold") is not None:
        return f"T = {info['threshold']:.3f}"
    if stage.key == "result" and "dice" in info:
        return f"Dice {info['dice']:.3f}"
    if stage.key == "edges" and info.get("skipped"):
        return "(sin operador)"
    if "pixels" in info:
        return f"{info['pixels']} px"
    return ""


def save_strip(stages, reference, path: Path, title: str = "") -> Path:
    figure = Figure(figsize=(2.4 * len(stages), 2.9))
    FigureCanvasAgg(figure)
    for i, stage in enumerate(stages):
        axis = figure.add_subplot(1, len(stages), i + 1)
        image = stage.image
        if stage.key in ("hu", "result"):
            image = np.clip(image, -160, 240)
        if image is not None:
            axis.imshow(image, cmap="gray", interpolation="nearest")
        if stage.mask is not None:
            axis.contour(stage.mask, levels=[0.5], colors="#ff4040", linewidths=0.8)
        if stage.key == "result" and reference is not None:
            axis.contour(reference, levels=[0.5], colors="#40d040", linewidths=0.8)
        axis.set_title(f"{stage.title}\n{describe(stage)}", fontsize=8)
        axis.axis("off")
    if title:
        figure.suptitle(title, fontsize=9)
    figure.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.8, wspace=0.05)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", type=int, required=True)
    parser.add_argument("--slice", type=int, required=True, help="índice del corte (base 0)")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "explore" / "lab.yaml")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    try:
        cfg = load_config(args.config.resolve())
        _, hu, labels, spacing = next(iter_case_slices(args.case, [args.slice], cfg["data_dir"]))
        reference = labels == 2
        stages = slice_stages(hu, labels > 0, cfg, spacing, reference)
        output = args.output or (Path(cfg["_output_dir"]) / "figures" /
                                 f"stages_case{args.case:03d}_slice{args.slice:03d}.png")
        print(save_strip(stages, reference, output, f"Caso {args.case}, corte {args.slice}"))
    except (OSError, ValueError, KeyError, IndexError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
