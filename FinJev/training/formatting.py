"""The model sees state/schema only, never labels, masks, counts or other answers."""
from __future__ import annotations

import json
from pathlib import Path

ENCODING_VERSION = 'systemone-independent-field-v1'
SYSTEM = ('Read the complete state and schema. For the requested field, output exactly one of its allowed '
          'option codes. Give no explanation.')


class ByteTokenizer:
    """Offline tokenizer for random tiny-model tests only; never used for 9B."""
    pad_token_id, eos_token_id, vocab_size = 0, 1, 260
    name_or_path, chat_template = 'finjev-smoke-byte-v1', 'smoke'

    def encode(self, text, add_special_tokens=False):
        return [b + 4 for b in text.encode()]

    def decode(self, ids, **kwargs):
        return bytes(i - 4 for i in ids if i >= 4).decode(errors='replace')

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        result = ''.join(f'<{m["role"]}>\n{m["content"]}\n' for m in messages) + '<assistant>\n'
        return self.encode(result) if tokenize else result

    def get_vocab(self):
        return {str(i): i for i in range(self.vocab_size)}

    def save_pretrained(self, directory):
        p = Path(directory); p.mkdir(parents=True, exist_ok=True)
        (p / 'smoke_tokenizer.json').write_text(json.dumps({'name': self.name_or_path}))


def options(question):
    if question['type'] == 'noul':
        return [('true', 'Yes: the proposition is true.'), ('false', 'No: the proposition is false.')]
    if question['type'] != 'score' or not isinstance(question.get('criteria'), list):
        raise ValueError('FinJev supports noul and ordered score fields')
    if not 2 <= len(question['criteria']) <= 26:
        raise ValueError('score fields require 2..26 options')
    return [(str(i), value) for i, value in enumerate(question['criteria'])]


def encode_field(request, field, tokenizer, max_length):
    if set(request) != {'state', 'questions'} or field not in request['questions']:
        raise ValueError('invalid SystemOne request')
    body = ['STATE:\n' + json.dumps(request['state'], ensure_ascii=False, separators=(',', ':'), allow_nan=False),
            '\nSCHEMA FIELDS:']
    selected = None
    for i, (name, question) in enumerate(request['questions'].items(), 1):
        body.append(f'\nFIELD {i}\nID: {name}\nTYPE: {question["type"]}\nINSTRUCTION: {question["instructions"]}\nALLOWED OPTIONS:')
        for j, (identifier, description) in enumerate(options(question)):
            body.append(f'OPTION {chr(65+j)}: ' + json.dumps(
                {'option_id': identifier, 'description': description}, ensure_ascii=False))
        body.append('END FIELD')
        if name == field:
            selected = i
    prompt = tokenizer.apply_chat_template(
        [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': '\n'.join(body)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt += f'FIELD {selected}:\n'
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(ids) > max_length:
        raise ValueError(f'Field {field} needs {len(ids)} tokens, exceeds max_length={max_length}; no state was truncated')
    option_ids = []
    for j in range(len(options(request['questions'][field]))):
        code = chr(65 + j)
        token = tokenizer.encode(code, add_special_tokens=False)
        if len(token) != 1 or tokenizer.decode(token) != code:
            raise ValueError(f'Option {code} is not one exact token for this tokenizer')
        option_ids.append(token[0])
    return ids, option_ids


def validate_observations(question, observations):
    if not observations:
        raise ValueError('missing real observation counts')
    k = len(options(question))
    informative = question['type'] == 'noul'
    for row in observations:
        if type(row.get('count')) is not int or row['count'] < 1:
            raise ValueError('observation counts must be positive integers')
        if question['type'] == 'noul':
            if row.get('value') not in (0, 1):
                raise ValueError('binary observations must be actual 0/1 outcomes')
        else:
            interval = row.get('interval')
            if (not isinstance(interval, list) or len(interval) != 2 or
                    any(type(v) is not int for v in interval) or not 0 <= interval[0] <= interval[1] < k):
                raise ValueError('invalid severity observation interval')
            informative |= interval != [0, k - 1]
    return informative


def prepare_case(item, tokenizer, max_length, task_weights, training):
    if item.get('format_version') != 3:
        raise ValueError('Training requires corrected format v3, not legacy v1/v2 epoch files')
    request = item['request']
    fields = []
    for name, question in request['questions'].items():
        obs = item['target_observations'][name]
        active = validate_observations(question, obs)
        if item.get('loss_mask', {}).get(name, active) != active:
            raise ValueError('loss mask disagrees with observation evidence')
        if sum(o['count'] for o in obs) != item['n_observations']:
            raise ValueError('field counts do not match the rendered observation group')
        weight = float(task_weights.get(name, 1.0)) if active else 0.0
        if training and not weight:
            continue  # schema still includes the question, independently of this loss mask
        ids, option_ids = encode_field(request, name, tokenizer, max_length)
        fields.append({'name': name, 'type': question['type'], 'input_ids': ids,
                       'option_ids': option_ids, 'observations': obs, 'task_weight': weight})
    normalizer = sum(field['task_weight'] for field in fields)
    if training and not normalizer:
        return None
    for field in fields:
        field['case_weight'] = field['task_weight'] / normalizer if normalizer else 0.0
    return {'set': item['set'], 'id': item['id'], 'group_id': item.get('group_id'),
            'outcome_y': item['outcome_y'], 'fields': fields}
