"""Immutable, indexed token caches and per-case field batching."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sqlite3
import zlib
from collections import Counter
from pathlib import Path

from .formatting import ENCODING_VERSION, prepare_case


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def tokenizer_hash(tokenizer):
    backend = getattr(tokenizer, 'backend_tokenizer', None)
    backend_config = json.loads(backend.to_str()) if backend is not None else None
    if backend_config is not None:
        # These two runtime settings are changed by encode() calls; the trainer
        # supplies its own padding and rejects long input without truncation.
        backend_config.pop('padding', None)
        backend_config.pop('truncation', None)
    payload = {'vocab': sorted(tokenizer.get_vocab().items()),
               'chat_template': tokenizer.chat_template, 'backend': backend_config,
               'special_tokens_map': getattr(tokenizer, 'special_tokens_map', {}),
               'token_ids': {name: getattr(tokenizer, name, None) for name in
                             ('pad_token_id', 'eos_token_id', 'bos_token_id', 'unk_token_id')},
               'sides': {name: getattr(tokenizer, name, None) for name in
                         ('padding_side', 'truncation_side')}}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load_mix(directory, smoke=False):
    directory = Path(directory)
    manifest = json.loads((directory / 'MANIFEST.json').read_text())
    if manifest.get('format_version') != 3 or manifest.get('status') != 'complete':
        raise ValueError('Run corrected sampling first: a complete v3 mix is required')
    if not smoke and not manifest.get('validated_release'):
        raise ValueError('Real training requires a validated source release')
    if not smoke and manifest.get('sampler_version') != 'finjev-group-sampling-v3.1':
        raise ValueError('Real training requires corrected sampling v3.1')
    if not manifest.get('epochs'):
        raise ValueError('the mix contains no training epochs')
    return manifest


def prepare_cache(source, expected_sha256, directory, tokenizer, token_hash, max_length,
                  task_weights, training):
    source, directory = Path(source), Path(directory)
    if file_hash(source) != expected_sha256:
        raise ValueError(f'Mix input fingerprint changed: {source}')
    identity = {'source': expected_sha256, 'tokenizer': token_hash, 'max_length': max_length,
                'weights': task_weights, 'training': training, 'encoding': ENCODING_VERSION}
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{source.name}.{signature[:20]}.sqlite'
    from filelock import FileLock
    with FileLock(str(path) + '.lock'):
        if path.exists():
            with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as db:
                meta = json.loads(db.execute('SELECT value FROM metadata').fetchone()[0])
            if meta['signature'] != signature:
                raise ValueError('token cache signature mismatch')
            return path, meta
        temporary = directory / f'.{path.name}.{os.getpid()}.partial'
        db = sqlite3.connect(temporary)
        db.execute('PRAGMA journal_mode=OFF')
        db.execute('CREATE TABLE cases (id INTEGER PRIMARY KEY, payload BLOB)')
        db.execute('CREATE TABLE metadata (value TEXT)')
        counts = Counter()
        with gzip.open(source, 'rt') as fh:
            for line in fh:
                item = json.loads(line)
                counts['source_cases'] += 1
                prepared = prepare_case(item, tokenizer, max_length, task_weights, training)
                if prepared is None:
                    counts['no_supervision_cases'] += 1
                    continue
                payload = zlib.compress(json.dumps(prepared, separators=(',', ':')).encode(), level=3)
                db.execute('INSERT INTO cases VALUES (?,?)', (counts['cases'], payload))
                counts['cases'] += 1
                counts['fields'] += len(prepared['fields'])
                if counts['cases'] % 2000 == 0:
                    db.commit()
                    print('TOKEN_CACHE', source.name, dict(counts), flush=True)
        if not counts['cases']:
            db.close()
            raise ValueError(f'No supervised cases remain: {source}')
        meta = {'signature': signature, 'identity': identity, **dict(counts)}
        db.execute('INSERT INTO metadata VALUES (?)', (json.dumps(meta),))
        db.commit(); db.close()
        temporary.replace(path)
        return path, meta


class CachedCases:
    def __init__(self, path, count):
        self.path, self.count, self._db, self._pid = str(path), int(count), None, None

    def __len__(self):
        return self.count

    def __getstate__(self):
        state = dict(self.__dict__); state['_db'] = None; state['_pid'] = None
        return state

    def __getitem__(self, index):
        if self._db is None or self._pid != os.getpid():
            self._db = sqlite3.connect(f'file:{self.path}?mode=ro&immutable=1', uri=True)
            self._pid = os.getpid()
        row = self._db.execute('SELECT payload FROM cases WHERE id=?', (int(index),)).fetchone()
        if row is None:
            raise IndexError(index)
        return json.loads(zlib.decompress(row[0]))


class CaseCollator:
    def __init__(self, pad_token_id):
        self.pad = pad_token_id

    def __call__(self, cases):
        import torch
        fields, case_indices = [], []
        for i, case in enumerate(cases):
            for field in case['fields']:
                fields.append(field); case_indices.append(i)
        length = max(len(f['input_ids']) for f in fields)
        ids = torch.full((len(fields), length), self.pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, field in enumerate(fields):
            n = len(field['input_ids'])
            ids[i, -n:] = torch.tensor(field['input_ids'])
            mask[i, -n:] = 1
        positions = (mask.cumsum(-1) - 1).clamp_min(0)
        return {'inputs': {'input_ids': ids, 'attention_mask': mask, 'position_ids': positions},
                'fields': fields, 'cases': cases, 'case_indices': case_indices}
