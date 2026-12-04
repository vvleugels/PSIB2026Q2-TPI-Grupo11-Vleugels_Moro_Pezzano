"""Render the pilot slice with greatest cleanup coverage loss for each patient."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / 'src'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from scripts.explore.glcm_classifier import load_manifest, run_dir, iter_pilot, stage_masks


def plot_audit(run_id):
    manifest = load_manifest(run_id)
    output = run_dir(run_id) / 'audit_overlays'
    output.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(run_dir(run_id) / 'audit_per_slice.csv')
    for patient in manifest['patients']:
        frame = table[table.case_id == patient['case_id']]
        eligible = frame[frame.target_pixels > 0]
        if eligible.empty:
            continue
        stages = list(dict.fromkeys(frame.stage))
        coverage = eligible.pivot(index='slice_index', columns='stage', values='covered_pixels')
        z = int((coverage[stages[0]] - coverage[stages[-1]]).idxmax())
        chosen = {**patient, 'target_slices': [z], 'control_slices': []}
        for _, hu, labels, _, target, _ in iter_pilot(chosen, Path(manifest['data_dir'])):
            masks = stage_masks(hu, labels > 0, manifest['baseline_config'])
            fig, axes = plt.subplots(1, len(masks), figsize=(4 * len(masks), 4))
            for ax, (name, mask) in zip(axes.flat, masks.items()):
                ax.imshow(hu.T, origin='lower', cmap='gray', vmin=-45, vmax=105)
                for boundary, color in ((target, 'lime'), (mask, 'red')):
                    if boundary.any() and not boundary.all():
                        ax.contour(boundary.T, levels=[.5], colors=[color], linewidths=.7, origin='lower')
                ax.set_title(name)
                ax.axis('off')
            fig.suptitle(f"Patient {patient['case_id']} / slice {z} — green: target >=10 mm; red: prediction")
            fig.tight_layout()
            path = output / f"case_{patient['case_id']:03d}.png"
            fig.savefig(path, dpi=120)
            plt.close(fig)
            print(path, flush=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    plot_audit(parser.parse_args().run_id)
