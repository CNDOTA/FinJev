"""Generate tiny, explicitly synthetic v3 fixtures for trainer tests, offline."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from .data import file_hash


def make_fixture(out, epochs=2):
    out = Path(out)
    out.mkdir(parents=True)
    meta_request = {'q': {'type': 'noul', 'instructions': 'Will this example have an adverse outcome?'},
                    'severity': {'type': 'score', 'instructions': 'Which outcome?',
                                 'criteria': ['normal', 'late', 'default', 'loss']}}
    def example(i, epoch=0):
        y = i % 2
        interval = [0, 3] if i == 0 else [2, 3] if y else [0, 1]
        return {'format_version': 3, 'set': 'synthetic_smoke', 'id': i, 'group_id': f'{epoch}:{i}',
                'outcome_y': y, 'n_observations': 1,
                'request': {'state': {'case': {'value': i + epoch}}, 'questions': meta_request},
                'targets': {'q': y, 'severity': interval},
                'target_observations': {'q': [{'value': y, 'count': 1}],
                                        'severity': [{'interval': interval, 'count': 1}]},
                'loss_mask': {'q': True, 'severity': interval != [0, 3]}}
    files = {}
    for filename, e in [(f'train_e{k}.jsonl.gz', k) for k in range(epochs)] + [('select.jsonl.gz', 0), ('select_population.jsonl.gz', 0)]:
        with gzip.open(out / filename, 'wt') as fh:
            for i in range(4):
                fh.write(json.dumps(example(i, e)) + '\n')
        files[filename] = {'sha256': file_hash(out / filename)}
    (out / 'MANIFEST.json').write_text(json.dumps({'format_version': 3, 'status': 'complete',
        'validated_release': False, 'synthetic_fixture': True, 'epochs': {str(i): {'n': 4} for i in range(epochs)},
        'files': files}, indent=2))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    print(make_fixture(a.out))
