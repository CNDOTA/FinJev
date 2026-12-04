"""Shared, dependency-light JevFinBench integrity checks."""
import hashlib
import json
import math
from pathlib import Path
from collections import defaultdict

VERSION = 'JevFinBench-v0.1'


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def render_state(value, compact=False):
    """A textual SystemOne state is already text; structured states need JSON."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':') if compact else None)


def representative_rows(rows):
    """First and longest request per source, preserving frozen row order."""
    sources = defaultdict(list)
    for row in rows:
        sources[row['set']].append(row)
    selected = set()
    for group in sources.values():
        selected.add(group[0]['id'])
        selected.add(max(group, key=lambda r: len(canonical(r['request'])))['id'])
    return [r for r in rows if r['id'] in selected]


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_lines(path):
    with Path(path).open() as f:
        for line in f:
            yield json.loads(line)


def load_manifest(root):
    value = json.loads((Path(root) / 'MANIFEST.json').read_text())
    if value.get('benchmark') != VERSION or value.get('status') != 'complete':
        raise ValueError('a complete, versioned JevFinBench release is required')
    return value


def checked_file(root, manifest, name):
    path = Path(root) / name
    if name not in manifest['files'] or file_hash(path) != manifest['files'][name]['sha256']:
        raise ValueError(f'benchmark fingerprint changed: {name}')
    return path


def option_count(question):
    if question['type'] == 'noul':
        return 2
    if question['type'] != 'score' or not 2 <= len(question.get('criteria', [])) <= 26:
        raise ValueError('only binary and ordered 2..26-level fields are supported')
    return len(question['criteria'])


def validate_probabilities(question, values):
    if len(values) != option_count(question):
        raise ValueError('wrong number of option probabilities')
    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in values):
        raise ValueError('invalid probability')
    if not math.isclose(sum(values), 1., abs_tol=1e-5):
        raise ValueError('option probabilities do not sum to one')


def validate_row(row):
    if row.get('format_version') != 3 or set(row['request']) != {'state', 'questions'}:
        raise ValueError('source must contain corrected, label-free v3 requests')
    if set(row['request']['questions']) != set(row['target_observations']):
        raise ValueError('question/observation mismatch')
    for name, q in row['request']['questions'].items():
        k = option_count(q)
        observations = row['target_observations'][name]
        if not observations or any(type(o['count']) is not int or o['count'] < 1 for o in observations):
            raise ValueError('real positive observation counts required')
        if sum(o['count'] for o in observations) != row['n_observations']:
            raise ValueError('observation counts disagree')
        active = q['type'] == 'noul'
        for observation in observations:
            if q['type'] == 'noul':
                if observation.get('value') not in (0, 1):
                    raise ValueError('binary gold must be an observed 0/1 outcome')
            else:
                lo, hi = observation['interval']
                if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi < k:
                    raise ValueError('invalid observed interval')
                active |= [lo, hi] != [0, k - 1]
        if row['loss_mask'][name] != active:
            raise ValueError('mask disagrees with actual outcome evidence')
