"""Outcome-frequency scores, including conflicting observations and censoring."""
import numpy as np


def binary_scores(probability, positives, negatives):
    p = np.asarray(probability, dtype=float)
    pos, neg = np.asarray(positives, dtype=float), np.asarray(negatives, dtype=float)
    weight = pos + neg
    if len(p) == 0 or not np.isfinite(p).all() or (weight <= 0).any():
        raise ValueError('empty or invalid binary evidence')
    total_pos, total_neg, total = pos.sum(), neg.sum(), weight.sum()
    order = np.argsort(p, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    ends = np.r_[starts[1:], len(order)]
    numerator, cumulative_neg = 0., 0.
    for lo, hi in zip(starts, ends):
        ix = order[lo:hi]
        a, b = pos[ix].sum(), neg[ix].sum()
        numerator += a * (cumulative_neg + .5 * b)
        cumulative_neg += b
    auc = float(numerator / (total_pos * total_neg)) if total_pos and total_neg else None
    tp, fp, ap = 0., 0., 0.
    for lo, hi in reversed(list(zip(starts, ends))):
        ix = order[lo:hi]
        increment = pos[ix].sum()
        tp += increment; fp += neg[ix].sum()
        if total_pos:
            ap += increment / total_pos * tp / (tp + fp)
    q = p.clip(1e-7, 1 - 1e-7)
    ece, bins = 0., np.minimum((p * 15).astype(int), 14)
    for b in range(15):
        ix = bins == b
        if ix.any():
            ece += abs((p[ix] * weight[ix]).sum() - pos[ix].sum()) / total
    return {'examples': len(p), 'observations': int(total), 'positives': int(total_pos),
            'negatives': int(total_neg), 'bad_rate': float(total_pos / total), 'auc': auc,
            'average_precision': float(ap) if total_pos else None,
            'brier': float((pos * (p - 1)**2 + neg * p**2).sum() / total),
            'nll': float((-pos * np.log(q) - neg * np.log1p(-q)).sum() / total),
            'ece_15bin_uncalibrated': float(ece)}


def ordinal_scores(records):
    n, exact_n, missing_n, nll, rps, absolute, exact_correct = 0, 0, 0, 0., 0., 0., 0
    for probability, observations in records:
        p = np.asarray(probability, dtype=float)
        k = len(p)
        for o in observations:
            lo, hi = o['interval']; count = o['count']
            if [lo, hi] == [0, k - 1]:
                missing_n += count
                continue
            n += count
            nll -= count * np.log(max(1e-12, p[lo:hi+1].sum()))
            if lo == hi:
                exact_n += count
                exact_correct += count * (int(p.argmax()) == lo)
                rps += count * np.mean((p.cumsum()[:-1] - (np.arange(k - 1) >= lo))**2)
                absolute += count * abs(np.dot(np.arange(k), p) - lo) / (k - 1)
    return {'informative_observations': n, 'exact_observations': exact_n,
            'uninformative_observations': missing_n,
            'interval_nll': float(nll / n) if n else None,
            'exact_accuracy': float(exact_correct / exact_n) if exact_n else None,
            'exact_normalized_rps': float(rps / exact_n) if exact_n else None,
            'exact_normalized_mae': float(absolute / exact_n) if exact_n else None}
