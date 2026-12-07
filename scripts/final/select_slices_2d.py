"""Select cases and slices from per-slice mask areas (one mask read per case); no 3D connected components."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import pandas as pd

from psib.core.config import load_config
from psib.core.data_io import case_spacing, list_cases, load_segmentation
from psib.core.dataset import select_slice_records

SCOPES = ('sample', 'all')


def selection_scope(cfg) -> str:
    """'sample' (default): a few reference-chosen slices per case. 'all': every case, every liver slice."""
    scope = str(cfg.get('selection', {}).get('scope', 'sample')).lower()
    if scope not in SCOPES:
        raise ValueError(f'selection.scope debe ser uno de {SCOPES}.')
    return scope


def selection_file(cfg) -> Path:
    """The 'all' scope writes its own file so the small 2D selection used by other steps survives."""
    name = 'selected_all_liver_slices.csv' if selection_scope(cfg) == 'all' else 'selected_cases_slices.csv'
    return Path(cfg['_output_dir']) / name


def select_all(cfg):
    """No selection: every case in data_dir and every axial slice with reference liver.

    Slices without liver are left out because the method only segments inside the liver
    mask: there the prediction and the tumour reference are both empty.
    """
    min_tumor = int(cfg.get('selection', {}).get('min_tumor_pixels', 20))
    rows = []
    for rank, case_id in enumerate(list_cases(cfg['data_dir']), 1):
        segmentation = load_segmentation(case_id, cfg['data_dir'])
        tumor_counts = np.count_nonzero(segmentation == 2, axis=(0, 1))
        liver_counts = np.count_nonzero(segmentation > 0, axis=(0, 1))
        depth = segmentation.shape[2]
        del segmentation
        spacing_z = case_spacing(case_id, cfg['data_dir'])[2] or 1.0
        liver_slices = [int(k) for k in np.flatnonzero(liver_counts)]
        for k in liver_slices:
            rows.append({'selection_rank': rank, 'case_id': case_id, 'slice_index': k, 'seed': None,
                         'selection_criteria': 'no selection: every slice with reference liver',
                         'slice_role': 'tumor' if tumor_counts[k] >= min_tumor else 'liver',
                         'tumor_area_px': int(tumor_counts[k]), 'liver_area_px': int(liver_counts[k]),
                         'slice_position_mm': k * spacing_z})
        print(f'Sin selección: caso {case_id}, {len(liver_slices)} de {depth} cortes con hígado', flush=True)
    if not rows:
        raise ValueError('No hay cortes con hígado en data_dir.')
    path = selection_file(cfg)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f'Saved {len(rows)} liver slices of {rows[-1]["selection_rank"]} cases to {path}', flush=True)
    return path


def select_2d(config_path):
    cfg = load_config(config_path)
    if selection_scope(cfg) == 'all':
        return select_all(cfg)
    settings = cfg.get('selection', {})
    available = list_cases(cfg['data_dir'])
    n_cases = int(settings.get('n_cases', 10))
    n_slices = int(settings.get('slices_per_case', 5))
    strategy = str(settings.get('slice_strategy', 'stratified'))
    gap_mm = float(settings.get('minimum_slice_gap_mm', 10.0))
    min_tumor = int(settings.get('min_tumor_pixels', 20))
    legacy_gap = int(settings.get('minimum_slice_gap', 2))
    seed = int(settings.get('seed', 2026))
    requested_ids = settings.get('case_ids')
    if not 3 <= n_slices <= 5:
        raise ValueError('Revisar n_cases y slices_per_case (3 a 5).')
    if requested_ids is None:
        if not 1 <= n_cases <= len(available):
            raise ValueError('n_cases debe estar entre 1 y la cantidad de casos disponibles.')
        chosen = sorted(np.random.default_rng(seed).choice(available, n_cases, replace=False).tolist())
        case_selection = 'seeded random sample'
    else:
        if (not isinstance(requested_ids, list) or not requested_ids
                or any(isinstance(case_id, bool) or not isinstance(case_id, int) or case_id < 0
                       for case_id in requested_ids)):
            raise ValueError('case_ids debe ser una lista no vacía de identificadores enteros no negativos.')
        if len(set(requested_ids)) != len(requested_ids):
            raise ValueError('case_ids no puede contener identificadores duplicados.')
        unavailable = sorted(set(requested_ids) - set(available))
        if unavailable:
            raise ValueError(f'Los casos solicitados no están disponibles en data_dir: {unavailable}.')
        chosen = list(requested_ids)
        n_cases = len(chosen)
        case_selection = 'explicitly selected case IDs'
    rows = []
    for rank, case_id in enumerate(chosen, 1):
        # One read of the whole mask, then per-slice counts (much faster than slice-by-slice gzip reads).
        segmentation = load_segmentation(case_id, cfg['data_dir'])
        tumor_counts = np.count_nonzero(segmentation == 2, axis=(0, 1))
        liver_counts = np.count_nonzero(segmentation > 0, axis=(0, 1))
        areas = [(k, int(tumor_counts[k]), int(liver_counts[k])) for k in range(segmentation.shape[2])]
        spacing_z = case_spacing(case_id, cfg['data_dir'])[2]
        del segmentation
        selected, shortages = select_slice_records(areas, n_slices, spacing_z or 1.0,
            strategy=strategy, minimum_gap_mm=gap_mm, min_tumor_pixels=min_tumor,
            legacy_minimum_gap=legacy_gap)
        if shortages:
            warnings.warn(f'Case {case_id}: ' + '; '.join(shortages), RuntimeWarning)
        gap_description = (f'minimum index gap={legacy_gap}' if strategy == 'area_top'
                           else f'minimum gap={gap_mm:g} mm')
        criteria = (f'2D-only reference selection; {case_selection}; strategy={strategy}; '
                    f'{gap_description}; min_tumor_pixels={min_tumor}; '
                    + ('shortage: ' + '; '.join(shortages) if shortages else 'all requested roles filled'))
        for row in selected:
            k = row['slice_index']
            rows.append({'selection_rank': rank, 'case_id': case_id, 'slice_index': k,
                         'seed': seed, 'selection_criteria':
                         criteria, 'slice_role': row['slice_role'],
                         'tumor_area_px': row['tumor_area_px'], 'liver_area_px': row['liver_area_px'],
                         'slice_position_mm': k * (spacing_z or 1.0)})
        print(f'Selección 2D: caso {case_id}, cortes {[r["slice_index"] for r in selected]}', flush=True)
    path = selection_file(cfg)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f'Saved {len(rows)} selected slices to {path}', flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config.yaml')
    parser.add_argument('--all', action='store_true',
                        help='sin selección: todos los casos y todos los cortes con hígado')
    args = parser.parse_args()
    if args.all:
        cfg = load_config(args.config)
        cfg.setdefault('selection', {})['scope'] = 'all'
        select_all(cfg)
    else:
        select_2d(args.config)


if __name__ == '__main__':
    main()
