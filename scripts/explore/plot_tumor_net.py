#!/usr/bin/env python3
"""Visualize reference, baseline, and a saved replacement network prediction."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from psib.core.data_io import load_case
from psib.explore.glcm_classifier import lesion_masks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',required=True)
    parser.add_argument('--prediction-dir',required=True)
    parser.add_argument('--baseline-dir',required=True)
    parser.add_argument('--cases',type=int,nargs='+',required=True)
    args=parser.parse_args()
    output=Path(args.prediction_dir)
    for case in args.cases:
        hu,labels,spacing=load_case(case,args.data_dir)
        target=lesion_masks(labels,spacing).target
        prediction=nib.as_closest_canonical(nib.load(output/f'case_{case:03d}.nii.gz')).get_fdata()>.5
        baseline=np.load(Path(args.baseline_dir)/f'case_{case:03d}'/'masks.npz')['baseline']
        z=int(np.argmax(target.sum(axis=(0,1)))) if target.any() else int(np.argmax((labels>0).sum(axis=(0,1))))
        fig,axes=plt.subplots(1,3,figsize=(12,4))
        for ax,mask,title in zip(axes,[target,baseline,prediction],['Reference ≥10 mm','Baseline','U-Net from scratch']):
            ax.imshow(hu[:,:,z].T,cmap='gray',vmin=-45,vmax=105,origin='lower')
            if mask[:,:,z].any():
                ax.contour(mask[:,:,z].T,levels=[.5],colors=['red'],linewidths=.8,origin='lower')
            ax.set_title(title);ax.axis('off')
        fig.suptitle(f'Patient {case}, slice {z} (largest eligible reference area; scores use full volume)')
        fig.tight_layout();fig.savefig(output/f'case_{case:03d}_comparison.png',dpi=140);plt.close(fig)


if __name__=='__main__':
    main()
