"""Fine-tune Clef-Flash's text backbone with LoRA through its native decision head."""
from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from FinJev.scripts import train_multisource
from training import data, formatting
from training.losses import SUPERVISED_LOSS_COMPONENTS, case_weighted_loss

train = train_multisource.train
REPO = 'Cloudflare/clef-flash'
REVISION = 'fb4417d31c1d0f9e7e77f1141b40aaede7491e00'
REFERENCE = Path(__file__).with_name('CLEF_REFERENCE.json')
DEFAULT_WEIGHTS = ROOT / 'FinJev/models/Clef-Flash-fb4417d'


def native_release(weights, reference):
    path = weights / 'joint_schema_model.py'
    if data.file_hash(path) != reference['files_sha256'][path.name]:
        raise ValueError('Clef native implementation differs from the pinned release')
    module_name = '_finjev_clef_flash_native'
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def option_columns(request, name, _tokenizer, _max_length):
    # The shared formatter validates labels and sets case weights. Clef uses
    # indices into native option logits instead of language-model token IDs.
    return [], list(range(len(formatting.options(request['questions'][name]))))


def encode_record(native, tokenizer, request, max_length):
    record = native.encode_record(tokenizer, request, max_length=1_000_000)
    if len(record.input_ids) > max_length:
        raise ValueError(f'Clef input has {len(record.input_ids)} tokens, exceeds {max_length}')
    for question in record.questions:
        expected = tuple(key for key, _ in formatting.options(request['questions'][question.question_id]))
        if question.option_ids != expected:
            raise ValueError(f'Clef option order differs for {question.question_id}')
    return record


def prepare_case(native, item, tokenizer, max_length, weights, training):
    case = formatting.prepare_case(item, tokenizer, max_length, weights, training)
    if case is not None:
        case['native_record'] = asdict(encode_record(native, tokenizer, item['request'], max_length))
    return case


class ClefCollator:
    def __init__(self, pad_token_id, *, native):
        self.pad_token_id = pad_token_id
        self.native = native

    def __call__(self, cases):
        records, fields, case_indices, selected = [], [], [], []
        for index, case in enumerate(cases):
            encoded = case['native_record']
            questions = tuple(self.native.EncodedQuestion(**q) for q in encoded['questions'])
            record = self.native.EncodedRecord(**{**encoded, 'questions': questions})
            records.append(record)
            question_indices = {q.question_id: i for i, q in enumerate(questions)}
            for field in case['fields']:
                fields.append(field)
                case_indices.append(index)
                selected.append((index, question_indices[field['name']]))
        inputs = self.native.collate_records(records, self.pad_token_id, torch.device('cpu'))
        return {'inputs': {'batch': inputs, 'selected': selected},
                'fields': fields, 'cases': cases, 'case_indices': case_indices}


def move_inputs(batch, device):
    inputs = batch['inputs']
    native_batch = {name: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
                    for name, value in inputs['batch'].items()}
    return {**inputs, 'batch': native_batch}


def forward(model, inputs):
    return model(**inputs)


class ClefLora(torch.nn.Module):
    def __init__(self, native_model):
        super().__init__()
        self.native_model = native_model

    def forward(self, batch, selected):
        rows = self.native_model(batch)
        return pad_sequence([rows[case_index][question_index] for case_index, question_index in selected],
                            batch_first=True)

    def disable_adapter(self):
        return self.native_model.language_model.disable_adapter()

    def save_pretrained(self, *args, **kwargs):
        return self.native_model.language_model.save_pretrained(*args, **kwargs)


def load_model(native, weights, reference, load_backbone, args, device):
    from safetensors.torch import load_file
    from transformers import Qwen3_5ForConditionalGeneration

    original = Qwen3_5ForConditionalGeneration.from_pretrained

    def from_local_release(_repo, **kwargs):
        if device.type == 'cuda':
            kwargs['device_map'] = {'': str(device)}
        return original(weights, **kwargs)

    with patch.object(Qwen3_5ForConditionalGeneration, 'from_pretrained', from_local_release):
        backbone = load_backbone(args, device)
    hidden_size = backbone.config.get_text_config().hidden_size
    if args.smoke:
        head = native.JointSchemaHead(hidden_size, width=16, routing_layers=1, layers=1, heads=2, feedforward=32)
    else:
        config_path = weights / 'joint_head_config.json'
        head_path = weights / 'joint_head.safetensors'
        for path in (config_path, head_path):
            if data.file_hash(path) != reference['files_sha256'][path.name]:
                raise ValueError(f'Pinned Clef model asset differs: {path.name}')
        config = json.loads(config_path.read_text())
        if config['hidden_size'] != hidden_size:
            raise ValueError('Clef head and backbone sizes differ')
        head = native.JointSchemaHead(**config)
        head.load_state_dict(load_file(head_path), strict=True)
    dtype = torch.bfloat16 if args.dtype == 'bf16' else torch.float32
    head = head.to(device=device, dtype=dtype).requires_grad_(False)
    return ClefLora(native.ClefModel(backbone, head))


def loss(logits, fields, **kwargs):
    return case_weighted_loss(logits, fields, **kwargs)


loss.component_names = SUPERVISED_LOSS_COMPONENTS


class SmokeTokenizer(formatting.ByteTokenizer):
    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=self.encode(text, add_special_tokens=add_special_tokens))


def main(argv=None):
    parser = ArgumentParser(add_help=False)
    parser.add_argument('--clef-model-dir', type=Path, default=DEFAULT_WEIGHTS)
    settings, training_args = parser.parse_known_args(argv)
    weights = settings.clef_model_dir.resolve()
    reference = json.loads(REFERENCE.read_text())
    if (reference['repo'], reference['revision']) != (REPO, REVISION):
        raise ValueError('Clef release reference changed')
    native = native_release(weights, reference)
    base_arguments = train.arguments
    base_config = train.config_for

    def arguments(options):
        args = base_arguments(options)
        if (args.model, args.model_revision) != (REPO, REVISION) or not args.offline:
            raise ValueError('Use the pinned Clef-Flash configuration and --offline')
        return args

    def config_for(*args, **kwargs):
        config = base_config(*args, **kwargs)
        config.update(model_route='clef_flash_native_frozen_head_lora', clef_trainer_sha256=data.file_hash(__file__),
                      clef_release_sha256=data.file_hash(REFERENCE))
        return config

    def tokenizer_for(args):
        if args.smoke:
            return SmokeTokenizer()
        from transformers import AutoTokenizer
        for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'config.json',
                     'model.safetensors.index.json'):
            if data.file_hash(weights / name) != reference['files_sha256'][name]:
                raise ValueError(f'Pinned Clef asset differs: {name}')
        tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True, trust_remote_code=False)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.padding_side = 'right'
        return tokenizer

    loader = partial(load_model, native, weights, reference, train.load_model)
    cache_version = f'clef-flash-native-{data.file_hash(__file__)}-{data.file_hash(REFERENCE)}'
    with ExitStack() as stack:
        stack.enter_context(patch.object(formatting, 'encode_field', option_columns))
        stack.enter_context(patch.object(data, 'prepare_case', partial(prepare_case, native)))
        stack.enter_context(patch.object(data, 'ENCODING_VERSION', cache_version))
        stack.enter_context(patch.multiple(train, arguments=arguments, config_for=config_for, tokenizer_for=tokenizer_for,
                                          load_model=loader, CaseCollator=partial(ClefCollator, native=native),
                                          move_inputs=move_inputs, forward=forward, case_weighted_loss=loss,
                                          evaluate=train.evaluate, save_checkpoint=train.save_checkpoint))
        stack.enter_context(patch.object(train_multisource, 'save_with_retention', train.save_checkpoint))
        train_multisource.main(training_args)


if __name__ == '__main__':
    main()
