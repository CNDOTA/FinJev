"""Strict, local-only loading of this project's ordinary LoRA checkpoints."""
import hashlib
import importlib.metadata
import json
import math
import re
from pathlib import Path


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def inspect_checkpoint(directory, model, training_manifest_sha256, scientific_config=None,
                       expected_training_code=None, expected_world_size=None):
    """Validate receipts and adapter tensors on CPU; never load a base model."""
    directory = Path(directory).resolve()
    if not directory.is_dir() or any('.partial' in part for part in directory.parts):
        raise ValueError('a complete, published checkpoint directory is required')
    required = ['adapter_config.json', 'adapter_model.safetensors', 'run_config.json',
                'progress.json', 'tokenizer_config.json', 'tokenizer.json']
    if any(not (directory/name).is_file() for name in required):
        raise ValueError('checkpoint is missing adapter/config/progress/tokenizer files')
    run = json.loads((directory/'run_config.json').read_text())
    config = json.loads((directory/'adapter_config.json').read_text())
    progress = json.loads((directory/'progress.json').read_text())
    if run.get('smoke') is not False:
        raise ValueError('synthetic/smoke checkpoints are not FinJev model results')
    if run.get('model') != model['repo'] or run.get('model_revision') != model['revision']:
        raise ValueError('checkpoint base model/revision differs from the pinned base')
    if run.get('manifest_sha256') != training_manifest_sha256:
        raise ValueError('checkpoint was trained on a different data release')
    if run.get('trainer_version') != 'finjev-field-lora-v1.1':
        raise ValueError('unsupported checkpoint trainer format')
    if expected_world_size is not None and run.get('world_size') != expected_world_size:
        raise ValueError('checkpoint training world size differs from the protocol')
    for name, expected in (expected_training_code or {}).items():
        if run.get('code_sha256', {}).get(name) != expected:
            raise ValueError(f'checkpoint training implementation differs: {name}')
    if type(progress.get('global_step')) is not int or progress['global_step'] < 1:
        raise ValueError('checkpoint must record a positive optimizer step')
    if not re.fullmatch('[0-9a-f]{64}', run.get('tokenizer_sha256', '')):
        raise ValueError('checkpoint tokenizer fingerprint is missing')
    # The trainer excludes these operational arguments from its run_config.
    for key, value in (scientific_config or {}).items():
        if key not in {'offline', 'log_every', 'data_dir', 'out', 'cache_dir'} and run.get(key) != value:
            raise ValueError(f'checkpoint scientific setting differs: {key}')
    if config.get('peft_type') != 'LORA' or config.get('task_type') != 'CAUSAL_LM':
        raise ValueError('only ordinary causal-LM LoRA checkpoints are supported')
    if config.get('bias', 'none') != 'none' or config.get('modules_to_save'):
        raise ValueError('checkpoint includes unsupported non-LoRA trainable modules')
    for name in ('use_dora', 'use_rslora', 'lora_bias', 'fan_in_fan_out', 'rank_pattern',
                 'alpha_pattern', 'layer_replication', 'target_parameters', 'trainable_token_indices',
                 'use_qalora', 'alora_invocation_tokens', 'loftq_config', 'corda_config',
                 'eva_config', 'lora_ga_config', 'arrow_config', 'megatron_config',
                 'exclude_modules', 'layers_to_transform', 'layers_pattern', 'ensure_weight_tying'):
        if config.get(name):
            raise ValueError(f'unsupported adapter variant: {name}')
    if config.get('init_lora_weights', True) is not True:
        raise ValueError('only the frozen ordinary-LoRA initialization is supported')
    for name in ('load_in_4bit', 'load_in_8bit', 'quantization_config', 'quantization'):
        if run.get(name):
            raise ValueError('quantized training needs a separately implemented/locked evaluation path')
    for adapter_key, run_key in [('r', 'lora_r'), ('lora_alpha', 'lora_alpha'), ('lora_dropout', 'lora_dropout')]:
        if config.get(adapter_key) != run.get(run_key):
            raise ValueError(f'adapter config disagrees with training receipt: {adapter_key}')
    selectors = config.get('target_modules')
    if (not isinstance(selectors, list) or not selectors
            or any(not isinstance(name, str) or not name for name in selectors)
            or len(selectors) != len(set(selectors))):
        raise ValueError('explicit unique LoRA target-module names are required')
    base_name = config.get('base_model_name_or_path')
    if base_name and not Path(base_name).is_absolute() and base_name != model['repo']:
        raise ValueError('adapter metadata names a different base repository')
    tensors = read_adapter_tensors(directory/'adapter_model.safetensors')
    # PEFT can save a large target set as suffixes. Recover concrete module
    # names from the tensor keys and use only these names on the pinned model.
    targets = sorted({key[len('base_model.model.'):].rsplit('.', 2)[0] for key in tensors})
    if any('.layers.' not in name or any(x in name for x in ('vision', 'visual', 'mtp', 'lm_head')) for name in targets):
        raise ValueError('LoRA targets must be language decoder projections only')
    matched_selectors = set()
    for target in targets:
        matches = {s for s in selectors if target == s or target.endswith('.' + s)}
        if not matches:
            raise ValueError(f'LoRA tensor target is absent from the adapter configuration: {target}')
        matched_selectors.update(matches)
    if matched_selectors != set(selectors):
        raise ValueError('adapter configuration names LoRA targets with no tensors')
    pairs = {f'base_model.model.{target}.lora_{side}.weight' for target in targets for side in ('A', 'B')}
    if set(tensors) != pairs:
        raise ValueError('checkpoint is missing or adding LoRA module tensor pairs')
    rank = config['r']
    if type(rank) is not int or rank < 1:
        raise ValueError('adapter rank must be a positive integer')
    for target in targets:
        a, b = (tensors[f'base_model.model.{target}.lora_{side}.weight'] for side in ('A', 'B'))
        if a.shape[0] != rank or b.shape[1] != rank or not a.numel() or not b.numel():
            raise ValueError('adapter tensor dimensions disagree with configured rank')
    tokenizer_files = sorted(p for p in directory.iterdir() if p.is_file() and (
        p.name.startswith(('tokenizer', 'chat_template', 'special_tokens', 'added_tokens'))
        or p.name in ('vocab.json', 'merges.txt')))
    files = {name: file_hash(directory/name) for name in required}
    files.update({p.name: file_hash(p) for p in tokenizer_files})
    return {'directory': str(directory), 'global_step': progress['global_step'],
            'run_config': run, 'adapter_config': config, 'files': files,
            'resolved_target_modules': targets,
            'adapter_tensors': len(tensors), 'adapter_parameters': sum(v.numel() for v in tensors.values()),
            'finite_cpu_tensors_verified': True, 'base_model_weights_loaded': False}


def read_adapter_tensors(path):
    import torch
    from safetensors.torch import load_file
    tensors = load_file(str(path), device='cpu')
    if not tensors:
        raise ValueError('empty LoRA tensor file')
    for name, tensor in tensors.items():
        if not re.fullmatch(r'base_model\.model\..+\.lora_[AB]\.weight', name) or tensor.ndim != 2:
            raise ValueError(f'unexpected/non-LoRA tensor: {name}')
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise ValueError(f'nonfinite or nonfloating adapter tensor: {name}')
    return tensors


def validate_state(expected, supplied):
    missing, extra = sorted(set(expected)-set(supplied)), sorted(set(supplied)-set(expected))
    shapes = sorted(k for k in set(expected) & set(supplied) if expected[k].shape != supplied[k].shape)
    if missing or extra or shapes:
        raise ValueError(f'incomplete/incompatible LoRA tensors: missing={missing}, unexpected={extra}, shapes={shapes}')


def attach_adapter(base_model, receipt):
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from FinJev.training.modeling import lora_targets
    if importlib.metadata.version('peft') != '0.21.0':
        raise RuntimeError('use the frozen PEFT 0.21.0 adapter runtime')
    for name, expected_hash in receipt['files'].items():
        if file_hash(Path(receipt['directory'])/name) != expected_hash:
            raise ValueError('checkpoint changed after inspection')
    if getattr(base_model, 'is_quantized', False) or getattr(base_model, 'is_loaded_in_4bit', False):
        raise ValueError('this entry point does not silently quantize or load QLoRA bases')
    targets = lora_targets(base_model)
    if set(targets) != set(receipt['resolved_target_modules']):
        raise ValueError('adapter targets differ from the pinned model language projections')
    config = LoraConfig.from_pretrained(receipt['directory'])
    config.target_modules = set(targets)
    config.inference_mode = True
    model = get_peft_model(base_model, config)
    tensors = read_adapter_tensors(Path(receipt['directory'])/'adapter_model.safetensors')
    expected = get_peft_model_state_dict(model, save_embedding_layers=False)
    validate_state(expected, tensors)
    result = set_peft_model_state_dict(model, tensors)
    if result.unexpected_keys:
        raise ValueError(f'PEFT rejected adapter keys: {result.unexpected_keys}')
    loaded = get_peft_model_state_dict(model, save_embedding_layers=False)
    for name, wanted in tensors.items():
        actual = loaded[name].detach().cpu()
        if not torch.equal(actual, wanted.to(actual.dtype)):
            raise ValueError(f'LoRA weights were not loaded exactly: {name}')
    for name, expected_hash in receipt['files'].items():
        if file_hash(Path(receipt['directory'])/name) != expected_hash:
            raise ValueError('checkpoint changed while loading')
    model.requires_grad_(False)
    return model.eval()


def compare_probabilities(before, after, tolerance=1e-5):
    """Compare label-free DEV probes before injection vs adapter-disabled model."""
    if len(before) != len(after):
        raise ValueError('base consistency probe omitted cases')
    maximum = 0.
    for (a, _), (b, _) in zip(before, after):
        if a.keys() != b.keys():
            raise ValueError('base consistency probe changed requested fields')
        for field in a:
            if len(a[field]) != len(b[field]):
                raise ValueError('base consistency probe changed option ordering/counts')
            if not a[field] or any(not math.isfinite(v) or not 0 <= v <= 1 for v in a[field]+b[field]):
                raise ValueError('invalid probabilities in base consistency probe')
            if not all(math.isclose(sum(p), 1., abs_tol=1e-5) for p in (a[field], b[field])):
                raise ValueError('invalid probability normalization in consistency probe')
            maximum = max(maximum, *(abs(x-y) for x, y in zip(a[field], b[field])))
    if maximum > tolerance:
        raise ValueError(f'adapter-disabled base predictions changed: max_abs={maximum}')
    return {'status': 'passed', 'cases': len(before), 'max_absolute_probability_difference': maximum,
            'absolute_tolerance': tolerance, 'labels_used': False}
