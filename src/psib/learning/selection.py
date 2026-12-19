"""Shared validation-only checkpoint and threshold selection policy."""
import numpy as np

THRESHOLDS = np.round(np.arange(.1,.901,.05),2).tolist()


def select_threshold(frame, minimum_recall=0.):
    if not 0 <= minimum_recall <= 1:
        raise ValueError('minimum_recall must lie in [0,1]')
    means=frame.groupby('threshold')[['dice','recall']].mean()
    candidates=means[means.recall>=minimum_recall]
    if candidates.empty:
        raise ValueError('No tested threshold meets the coverage floor')
    # idxmax chooses the lower threshold on exact Dice ties.
    threshold=float(candidates.dice.idxmax())
    return threshold, float(means.loc[threshold,'dice']), float(means.loc[threshold,'recall'])
