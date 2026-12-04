from __future__ import annotations

import numpy as np


def binary_metrics(y, probability):
    y, p = np.asarray(y, dtype=float), np.asarray(probability, dtype=float)
    if len(y) != len(p) or not len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError('Evaluation needs real binary outcomes, not severity midpoints or grouped soft targets')
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError('invalid probabilities')
    order = np.argsort(p, kind='stable')
    ranks = np.empty(len(p), dtype=float)
    sorted_p = p[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_p)) + 1]
    ends = np.r_[starts[1:], len(p)]
    for start, end in zip(starts, ends):
        ranks[order[start:end]] = (start + 1 + end) / 2
    positives, negatives = int(y.sum()), int((1 - y).sum())
    auc = ((ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)
           if positives and negatives else None)
    ece = 0.0
    bins = np.minimum((p * 15).astype(int), 14)
    for i in range(15):
        selected = bins == i
        if selected.any():
            ece += selected.mean() * abs(y[selected].mean() - p[selected].mean())
    q = p.clip(1e-7, 1 - 1e-7)
    return {'n': len(y), 'bad_rate': float(y.mean()), 'auc': None if auc is None else float(auc),
            'brier': float(np.mean((p - y)**2)), 'nll': float(np.mean(-y*np.log(q)-(1-y)*np.log1p(-q))),
            'ece_uncalibrated': float(ece)}
