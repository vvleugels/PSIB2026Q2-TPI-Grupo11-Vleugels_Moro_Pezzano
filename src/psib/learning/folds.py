"""Patient-level nested holdouts; no model outcomes are used to form groups."""
import numpy as np


def balanced_groups(records, capacities, seed):
    """Distribute healthy cases and tumor burden across capacity-limited groups."""
    rng = np.random.default_rng(seed)
    groups = [[] for _ in capacities]
    remaining = np.array(capacities, dtype=int)
    if remaining.sum() != len(records) or (remaining < 0).any():
        raise ValueError('Group capacities must partition the cohort')
    # Separate zero-target patients, then spread ascending burdens in small blocks.
    healthy = [r for r in records if r['eligible_volume_ml'] == 0]
    positive = [r for r in records if r['eligible_volume_ml'] > 0]
    rng.shuffle(healthy)
    positive.sort(key=lambda r: (r['eligible_volume_ml'], r['case_id']))
    for population in (healthy, positive):
        counts = np.zeros(len(groups), dtype=int)
        for record in population:
            available = np.flatnonzero(remaining > 0)
            # Allocate proportionally for unequal inner train/validation sizes.
            ratios = counts[available] / np.maximum(np.array(capacities)[available], 1)
            choices = available[np.isclose(ratios, ratios.min())]
            index = int(rng.choice(choices))
            groups[index].append(int(record['case_id']))
            counts[index] += 1
            remaining[index] -= 1
    return [sorted(group) for group in groups]


def make_folds(records, seed=2026, validation_count=21, n_folds=5):
    ids = [r['case_id'] for r in records]
    hashes = [r['ct_sha256'] for r in records]
    if len(set(ids)) != len(ids) or len(set(hashes)) != len(hashes):
        raise ValueError('Duplicate patient ID or CT identity in cohort')
    if n_folds < 2 or len(ids) < n_folds:
        raise ValueError('Insufficient patients for folds')
    capacities = [len(ids)//n_folds + (i < len(ids)%n_folds) for i in range(n_folds)]
    outer = balanced_groups(records, capacities, seed)
    folds = []
    for index, evaluation in enumerate(outer):
        development = [r for r in records if r['case_id'] not in evaluation]
        if not 0 < validation_count < len(development):
            raise ValueError('Validation must leave training patients')
        train, validation = balanced_groups(development, [len(development)-validation_count, validation_count], seed+index+1)
        folds.append(dict(fold=index, training_ids=train, validation_ids=validation, evaluation_ids=evaluation))
    return dict(schema=1, seed=seed, evidence='internal development; cohort previously examined', folds=folds)
