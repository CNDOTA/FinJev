"""Proper decision losses over allowed options, normalized within a real case."""
from __future__ import annotations

import torch
import torch.nn.functional as F

SUPERVISED_LOSS_COMPONENTS = ('bce', 'brier', 'ordinal_nll', 'rps', 'kl')


def field_loss(logits, field, *, brier_weight=.5, rps_weight=.5,
               reference_logits=None, kl_weight=.02, record=None):
    logp = F.log_softmax(logits.float(), dim=-1)
    p = logp.exp()
    n = sum(o['count'] for o in field['observations'])
    if field['type'] == 'noul':
        target = sum(o['value'] * o['count'] for o in field['observations']) / n
        # Option A is true/yes (bad outcome), not the integer class index 1.
        loss = -target * logp[0] - (1 - target) * logp[1]
        brier = brier_weight * (p[0] - target).square()
        if record is not None:
            record('bce', loss)
            record('brier', brier)
        loss = loss + brier
    else:
        loss = logits.float().sum() * 0
        k = len(logits)
        if all(o['interval'] == [0, k - 1] for o in field['observations']):
            return loss
        cdf = p.cumsum(-1)[:-1]
        for observation in field['observations']:
            lo, hi = observation['interval']
            weight = observation['count'] / n
            if lo == 0 and hi == k - 1:
                continue
            nll = -(weight * torch.logsumexp(logp[lo:hi+1], dim=-1))
            loss = loss + nll
            if record is not None:
                record('ordinal_nll', nll)
            if lo == hi and rps_weight:
                truth_cdf = (torch.arange(k - 1, device=logits.device) >= lo).float()
                rps = weight * rps_weight * (cdf - truth_cdf).square().mean()
                loss = loss + rps
                if record is not None:
                    record('rps', rps)
    if reference_logits is not None and kl_weight and field['task_weight']:
        ref = F.log_softmax(reference_logits.float(), dim=-1)
        kl = kl_weight * (p * (logp - ref)).sum()
        loss = loss + kl
        if record is not None:
            record('kl', kl)
    return loss


def case_weighted_loss(vocab_logits, fields, *, reference_logits=None, component_sums=None, **kwargs):
    total = vocab_logits.float().sum() * 0
    contributions = {key: [] for key in SUPERVISED_LOSS_COMPONENTS} if component_sums is not None else None
    def record(name, value):
        contributions[name].append(value.detach() * case_weight)

    for i, field in enumerate(fields):
        case_weight = field['case_weight']
        if not case_weight:
            continue
        indices = torch.tensor(field['option_ids'], device=vocab_logits.device)
        logits = vocab_logits[i].index_select(0, indices)
        ref = reference_logits[i].index_select(0, indices) if reference_logits is not None else None
        total = total + case_weight * field_loss(
            logits, field, reference_logits=ref,
            record=record if contributions is not None else None, **kwargs)
    if contributions is not None:
        for index, values in enumerate(contributions.values()):
            if values:
                component_sums[index].add_(torch.stack(values).sum())
    return total
