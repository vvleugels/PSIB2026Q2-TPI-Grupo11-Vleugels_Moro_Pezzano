"""Readers for the result folders shown by the GUI (no Tk): runs, 3D tables, figures, CSV previews."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def fmt(value, digits: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return "—" if not np.isfinite(number) else f"{number:.{digits}f}"


def completed_runs(output_dir: Path, kind: str = "segmentation") -> list[Path]:
    """Completed run folders under ``output_dir/kind``, newest first (by run.json time)."""
    runs = []
    for state in (Path(output_dir) / kind).glob("*/run.json"):
        try:
            if json.loads(state.read_text(encoding="utf-8")).get("status") == "completed":
                runs.append(state.parent)
        except (OSError, ValueError):
            continue
    return sorted(runs, key=lambda path: (path / "run.json").stat().st_mtime, reverse=True)


def latest_output(base: Path, pattern: str = "*") -> Path | None:
    """Newest sub-folder of ``base`` matching ``pattern`` (by modification time)."""
    folders = [path for path in Path(base).glob(pattern) if path.is_dir()] if Path(base).is_dir() else []
    return max(folders, key=lambda path: path.stat().st_mtime) if folders else None


def result_files(folder: Path | None, recursive: bool = True) -> list[Path]:
    """Images first, then CSV tables (prediction masks and other files are skipped)."""
    if folder is None or not Path(folder).is_dir():
        return []
    paths = Path(folder).rglob("*") if recursive else Path(folder).glob("*")
    files = [p for p in paths if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES | {".csv"}]
    # Images before tables, files of the folder itself before those of sub-folders.
    return sorted(files, key=lambda p: (p.suffix.lower() not in IMAGE_SUFFIXES,
                                        len(p.relative_to(folder).parts), str(p).lower()))


GENERAL = "Generales"

# Names shown in the GUI for the CSV files the scripts write (unknown files get a cleaned-up stem).
TABLE_NAMES = {
    "configurations": "Configuración",
    "summary": "Resumen",
    "selected_cases_slices": "Casos y cortes seleccionados",
    "metrics_per_case": "Métricas por caso",
    "metrics_per_slice": "Métricas por corte",
    "case_summary": "Resumen por caso",
    "edge_metrics_summary": "Bordes · resumen",
    "edge_metrics_per_case": "Bordes · por caso",
    "edge_metrics_per_slice": "Bordes · por corte",
    "lesion_size_metrics": "Métricas por tamaño de lesión",
    "per_case": "Resultados por caso",
    "per_slice": "Resultados por corte",
    "morphology_3d_per_case": "Referencia 3D · por caso",
    "morphology_3d_per_lesion": "Referencia 3D · por lesión",
    "morphology_3d_prediction_per_case": "Segmentación 3D · por caso",
    "morphology_3d_prediction_per_lesion": "Segmentación 3D · componentes",
    "morphology_3d_prediction_lesions": "Segmentación 3D · lesiones emparejadas",
    "morphology_3d_prediction_by_size": "Segmentación 3D · por tamaño",
    "false_positive_components": "Falsos positivos 3D",
    "tumor_geometry": "Geometría del tumor",
    "texture_summary": "Textura · resumen",
    "texture_per_region": "Textura · por región",
    "texture_per_case": "Textura · por caso",
    "texture_difference_summary": "Textura · diferencias (resumen)",
    "texture_case_differences": "Textura · diferencias por caso",
    "texture_levels_sensitivity": "Textura · sensibilidad a niveles de gris",
    "dataset_inventory": "Inventario del dataset",
    "dataset_context_table": "Contexto del dataset",
    "candidate_pool": "Casos candidatos",
}


def table_label(path: Path, folder: Path) -> str:
    """Readable name of a CSV, with its sub-folder in parentheses when it is not at the top."""
    stem = path.stem.lower()
    name = TABLE_NAMES.get(stem) or stem.replace("_", " ").capitalize()
    parents = path.relative_to(folder).parts[:-1]
    return f"{name} ({'/'.join(parents)})" if parents else name


@dataclass(frozen=True)
class FigureEntry:
    group: str          # "Caso 003" or GENERAL
    item: str           # "corte 056", or a short name for figures without a slice
    path: Path


@dataclass
class ResultCatalog:
    tables: list[tuple[str, Path]]      # (label, path), in display order
    figures: list[FigureEntry]          # ordered by group (general first, then case) and item

    def groups(self) -> list[str]:
        return list(dict.fromkeys(entry.group for entry in self.figures))

    def items(self, group: str) -> list[FigureEntry]:
        return [entry for entry in self.figures if entry.group == group]


_CASE = re.compile(r"case_?(\d+)", re.IGNORECASE)
_SLICE = re.compile(r"slice_?(\d+)", re.IGNORECASE)


def _figure_entry(path: Path, folder: Path) -> tuple[tuple, FigureEntry]:
    relative = path.relative_to(folder)
    case = _CASE.search(path.stem)
    slice_ = _SLICE.search(path.stem)
    if case is None:
        name = path.stem.replace("_", " ")
        if len(relative.parts) > 1:
            name = f"{name} ({'/'.join(relative.parts[:-1])})"
        return (0, -1, 0, name.lower()), FigureEntry(GENERAL, name, path)
    case_id = int(case.group(1))
    rest = (_SLICE.sub("", _CASE.sub("", path.stem))).strip("_ ").replace("_", " ")
    if slice_ is not None:
        number = int(slice_.group(1))
        item = f"corte {number:03d}" + (f" · {rest}" if rest and rest != "none" else "")
        return (1, case_id, number, item), FigureEntry(f"Caso {case_id:03d}", item, path)
    return (1, case_id, -1, rest), FigureEntry(f"Caso {case_id:03d}", rest or path.stem, path)


def result_catalog(folder: Path | None) -> ResultCatalog:
    """Tables and figures of a result folder, figures grouped by case (and slice when the name has one)."""
    files = result_files(folder)
    if not files:
        return ResultCatalog([], [])
    folder = Path(folder)
    tables, used = [], set()
    for path in (p for p in files if p.suffix.lower() == ".csv"):
        label = table_label(path, folder)
        if label in used:   # two files with the same readable name: fall back to the file path
            label = f"{label} · {path.relative_to(folder).as_posix()}"
        used.add(label)
        tables.append((label, path))
    keyed = [_figure_entry(path, folder) for path in files if path.suffix.lower() in IMAGE_SUFFIXES]
    keyed.sort(key=lambda pair: pair[0])
    figures, seen = [], set()
    for _, entry in keyed:
        item = entry.item
        if (entry.group, item) in seen:   # e.g. the same slice under two configurations
            item = f"{item} ({entry.path.parent.name})"
            entry = FigureEntry(entry.group, item, entry.path)
        seen.add((entry.group, item))
        figures.append(entry)
    return ResultCatalog(tables, figures)


def _short_number(text: str) -> str:
    """Long decimals (0.22506234413965087) shown with 4 decimals; everything else unchanged."""
    if "." not in text or len(text.split(".")[-1]) <= 4:
        return text
    try:
        return f"{float(text):.4f}"
    except ValueError:
        return text


def read_table(path: Path, max_rows: int = 5000) -> tuple[list[str], list[list[str]], int]:
    """Header, first ``max_rows`` rows (long decimals shortened) and total row count of a CSV."""
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        rows, total = [], 0
        for row in reader:
            total += 1
            if total <= max_rows:
                rows.append([_short_number(value) for value in row])
    return header, rows, total


def read_rows(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def reference_3d_rows(output: Path) -> list[tuple]:
    rows = []
    for row in read_rows(Path(output) / "morphology_3d_per_case.csv"):
        diameter = row.get("max_axial_feret_all_mm", row.get("max_axial_feret_mm"))
        rows.append((f"{int(row['case_id']):03d}", row["connected_components_6"], row.get("lesions_ge10mm", "—"),
                     fmt(row["tumor_volume_cm3"], 2), fmt(diameter)))
    return rows


def prediction_3d_rows(output: Path) -> tuple[list[tuple], list[str]]:
    rows = []
    for row in read_rows(Path(output) / "morphology_3d_prediction_per_case.csv"):
        rows.append((f"{int(row['case_id']):03d}", fmt(row["dice_3d_clean"], 3), fmt(row["reference_volume_cm3"], 1),
                     fmt(row["prediction_clean_volume_cm3"], 1),
                     f"{row.get('covered_lesions', '—')} / {row.get('reference_lesions', '—')}",
                     row.get("false_positive_components", "—")))
    lines = []
    by_size = Path(output) / "morphology_3d_prediction_by_size.csv"
    if by_size.is_file():
        for row in read_rows(by_size):
            if row["size_group"] in ("all", "<10 mm", ">=10 mm", ">=20 mm"):
                lines.append(f"{row['size_group']}: {row.get('n_covered', '—')}/{row['n_lesions']} cubiertas ≥50 % "
                             f"· Dice lesión {fmt(row['mean_lesion_dice'], 2)}")
    return rows, lines


def figure_note(path: Path, notes_file: Path = ROOT / "figure_notes.yaml") -> str:
    """Explanation of a figure from figure_notes.yaml (exact stem or ``prefix*``)."""
    try:
        notes = yaml.safe_load(notes_file.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        notes = {}
    note = notes.get(path.stem) if isinstance(notes, dict) else None
    if note is None and isinstance(notes, dict):
        prefixes = [str(key) for key in notes if str(key).endswith("*") and path.stem.startswith(str(key)[:-1])]
        if prefixes:
            note = notes[max(prefixes, key=len)]
    if note:
        return str(note).strip()
    match = re.search(r"case_(\d+)_slice_(\d+)", path.stem, flags=re.IGNORECASE)
    if match:
        return f"Caso {int(match.group(1)):03d}, corte {int(match.group(2))}: imagen, predicción y referencia."
    return path.name


def csv_preview_image(path: Path, max_rows: int = 35, max_columns: int = 8):
    """PIL image with the first rows of a CSV (for the image viewer)."""
    from PIL import Image, ImageDraw, ImageFont
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = [row[:max_columns] for _, row in zip(range(max_rows), csv.reader(stream))]
    if not rows:
        raise ValueError("El archivo no tiene filas.")
    columns = max(len(row) for row in rows)
    widths = [min(240, max(70, max((len(row[i]) if i < len(row) else 0) for row in rows) * 7 + 10))
              for i in range(columns)]
    image = Image.new("RGB", (sum(widths) + 16, len(rows) * 22 + 14), "white")
    draw, font = ImageDraw.Draw(image), ImageFont.load_default()
    for r, row in enumerate(rows):
        x, y = 8, r * 22 + 5
        if r == 0:
            draw.rectangle((0, 0, image.width, 22), fill="#E9EFF7")
        for c, width in enumerate(widths):
            draw.text((x + 3, y), (row[c] if c < len(row) else "")[:32], font=font,
                      fill="#20334F" if r == 0 else "#3B4C63")
            x += width
        draw.line((8, y + 17, image.width - 8, y + 17), fill="#E3E9F2")
    return image
