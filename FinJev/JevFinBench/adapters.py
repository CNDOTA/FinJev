"""Pinned, reviewed native decision heads; label-free requests only."""
import importlib.util
import json
import sys
from pathlib import Path

import torch

from .common import file_hash, option_count, render_state


def reviewed_module(path, entry):
    source = path / entry['native_code']
    if file_hash(source) != entry['native_code_sha256']:
        raise ValueError('native implementation differs from the reviewed revision')
    name = '_jevfinbench_' + entry['loader']
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def ensure_cuda_placement(model):
    """Verify CUDA placement even when a single-device loader omits dispatch metadata."""
    placement = getattr(model, 'hf_device_map', None)
    if placement is None:
        if torch.cuda.device_count() != 1:
            raise RuntimeError('missing device placement metadata for a multi-GPU model')
        device = torch.device('cuda', torch.cuda.current_device())
        model.to(device)
        tensors = list(model.parameters()) + list(model.buffers())
        if not tensors or {tensor.device for tensor in tensors} != {device}:
            raise RuntimeError('single-GPU model is not fully resident on the allocated CUDA device')
        placement = model.hf_device_map = {'': str(device)}
    if any(str(device) in ('cpu', 'disk') for device in placement.values()):
        raise RuntimeError('benchmark refuses implicit CPU/disk offload')
    return placement


def load_backbone(path, dtype):
    import transformers
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    cls = getattr(transformers, config.architectures[0])
    # Each case can expand to multiple schema questions. Keep activation room
    # on every device rather than filling early devices almost entirely with weights.
    reserve = int(2.5 * 1024**3)
    max_memory = {i: torch.cuda.get_device_properties(i).total_memory - reserve
                  for i in range(torch.cuda.device_count())}
    if any(value <= 0 for value in max_memory.values()):
        raise RuntimeError('GPU capacity is insufficient for the activation reserve')
    model, info = cls.from_pretrained(path, dtype=dtype, device_map='auto', max_memory=max_memory,
                                     local_files_only=True, trust_remote_code=False,
                                     use_safetensors=True, attn_implementation='sdpa', output_loading_info=True)
    if info.get('missing_keys') or info.get('mismatched_keys'):
        raise ValueError(f'incomplete native backbone: {info}')
    ensure_cuda_placement(model)
    model.config.use_cache = False
    return model.eval()


def tokenizer_for(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = 'left'
    return tok


class Clef:
    def __init__(self, path, entry, dtype, max_tokens):
        from safetensors.torch import load_file
        self.native = reviewed_module(path, entry)
        self.model = load_backbone(path, dtype)
        self.tokenizer = tokenizer_for(path)
        self.embedding = self.model.get_output_embeddings().weight
        self.head = self.native.JointSchemaHead(**json.loads((path / 'joint_head_config.json').read_text()))
        self.head.load_state_dict(load_file(str(path / 'joint_head.safetensors')), strict=True)
        self.head.to(device=self.embedding.device, dtype=dtype).eval()
        self.text_model = self.model.model.language_model
        self.device = self.text_model.embed_tokens.weight.device
        self.max_tokens = max_tokens

    @torch.inference_mode()
    def score(self, requests):
        # The release encoder silently clips state at its bound. Encode without
        # clipping first, then enforce our common fail-on-overlength contract.
        encoded = [self.native.encode_record(self.tokenizer, r, max_length=1_000_000) for r in requests]
        if any(len(r.input_ids) > self.max_tokens for r in encoded):
            raise ValueError('input exceeds max_tokens; no facts were truncated')
        batch = self.native.collate_records(encoded, self.tokenizer.pad_token_id, self.device)
        hidden = self.text_model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'],
                                 use_cache=False, return_dict=True).last_hidden_state
        device = self.embedding.device
        logits = self.head(hidden.to(device), batch['input_ids'].to(device),
                           batch['attention_mask'].to(device), batch['records'], self.embedding)
        result = []
        for request, record, fields in zip(requests, encoded, logits):
            values = {}
            for q, field in zip(record.questions, fields):
                p = dict(zip(q.option_ids, field.float().softmax(-1).tolist()))
                ids = ['true', 'false'] if request['questions'][q.question_id]['type'] == 'noul' else [str(i) for i in range(len(p))]
                values[q.question_id] = [p[k] for k in ids]
            result.append((values, len(record.input_ids)))
        return result


class Omni:
    def __init__(self, path, entry, dtype, max_tokens):
        self.native = reviewed_module(path, entry)
        self.model = load_backbone(path, dtype)
        self.tokenizer = tokenizer_for(path)
        self.device = self.model.get_input_embeddings().weight.device
        config = json.loads((path / 'decision_config.json').read_text())
        self.head = self.native._Head256(config['hidden_size']).to(self.device).eval()
        self.head.load_state_dict(torch.load(path / 'head.pt', map_location=self.device, weights_only=True), strict=True)
        _, decoder = self.native._find_backbone(self.model)
        self.capture = {}
        decoder.register_forward_hook(lambda _m, _a, out: self.capture.__setitem__(
            'hidden', (out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0])[:, -1].float()))
        self.max_tokens = max_tokens

    @torch.inference_mode()
    def score(self, requests):
        items = []
        for i, request in enumerate(requests):
            for name, q in request['questions'].items():
                options = ['Yes', 'No'] if q['type'] == 'noul' else q['criteria']
                prompt = self.native._prompt(render_state(request['state']), q['instructions'], options)
                text = self.tokenizer.apply_chat_template(
                    [{'role': 'user', 'content': [{'type': 'text', 'text': prompt}]}],
                    add_generation_prompt=True, tokenize=False, enable_thinking=False)
                items.append((i, name, len(options), text))
        encoded = self.tokenizer([x[3] for x in items], return_tensors='pt', padding=True,
                                 add_special_tokens=False, truncation=False).to(self.device)
        lengths = encoded['attention_mask'].sum(-1).tolist()
        if max(lengths) > self.max_tokens:
            raise ValueError('input exceeds max_tokens; no facts were truncated')
        self.capture.clear()
        self.model(**encoded, use_cache=False, logits_to_keep=1)
        counts = torch.tensor([x[2] for x in items], device=self.device)
        logits = self.head(self.capture['hidden'].to(self.device), counts)
        result = [({}, 0) for _ in requests]
        for (i, name, k, _), logit, tokens in zip(items, logits, lengths):
            result[i][0][name] = logit[:k].float().softmax(-1).tolist()
            result[i] = (result[i][0], result[i][1] + tokens)
        return result


def qwen_prompt(request, selected, tokenizer):
    parts = ['STATE:\n' + render_state(request['state'], compact=True), '\nSCHEMA FIELDS:']
    for i, (name, q) in enumerate(request['questions'].items(), 1):
        parts.append(f'\nFIELD {i}\nID: {name}\nTYPE: {q["type"]}\nINSTRUCTION: {q["instructions"]}\nALLOWED OPTIONS:')
        options = [('true', 'Yes: the proposition is true.'), ('false', 'No: the proposition is false.')] \
            if q['type'] == 'noul' else [(str(j), s) for j, s in enumerate(q['criteria'])]
        for j, (key, description) in enumerate(options):
            parts.append(f'OPTION {chr(65+j)}: ' + json.dumps({'option_id': key, 'description': description}, ensure_ascii=False))
        parts.append('END FIELD')
        if name == selected:
            field = i
    text = tokenizer.apply_chat_template([
        {'role': 'system', 'content': 'Read the complete state and schema. For the requested field, output exactly one of its allowed option codes. Give no explanation.'},
        {'role': 'user', 'content': '\n'.join(parts)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return text + f'FIELD {field}:\n'


class Qwen:
    def __init__(self, path, entry, dtype, max_tokens):
        self.model = load_backbone(path, dtype)
        self.tokenizer = tokenizer_for(path)
        self.device = self.model.get_input_embeddings().weight.device
        self.max_tokens = max_tokens
        self.codes = []
        for j in range(26):
            code = chr(65+j)
            ids = self.tokenizer.encode(code, add_special_tokens=False)
            if len(ids) != 1 or self.tokenizer.decode(ids) != code:
                raise ValueError('option code must be one exact token')
            self.codes.append(ids[0])

    @torch.inference_mode()
    def score(self, requests):
        items = [(i, name, option_count(q), qwen_prompt(r, name, self.tokenizer))
                 for i, r in enumerate(requests) for name, q in r['questions'].items()]
        encoded = self.tokenizer([x[3] for x in items], return_tensors='pt', padding=True,
                                 add_special_tokens=False, truncation=False).to(self.device)
        lengths = encoded['attention_mask'].sum(-1).tolist()
        if max(lengths) > self.max_tokens:
            raise ValueError('input exceeds max_tokens; no facts were truncated')
        positions = (encoded['attention_mask'].cumsum(-1)-1).clamp_min(0)
        logits = self.model(**encoded, position_ids=positions, use_cache=False, logits_to_keep=1).logits[:, -1]
        result = [({}, 0) for _ in requests]
        for (i, name, k, _), logit, tokens in zip(items, logits, lengths):
            result[i][0][name] = logit[self.codes[:k]].float().softmax(-1).tolist()
            result[i] = (result[i][0], result[i][1] + tokens)
        return result


def load(entry, dtype, max_tokens):
    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(entry['repo'], revision=entry['revision'], local_files_only=True))
    adapter = {'clef': Clef, 'omni': Omni, 'qwen': Qwen}[entry['loader']](path, entry, dtype, max_tokens)
    return adapter
