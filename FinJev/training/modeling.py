from __future__ import annotations

import torch

MODEL = 'Qwen/Qwen3.5-9B'
REVISION = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'


def tiny_config():
    from transformers import Qwen3_5TextConfig
    return Qwen3_5TextConfig(
        vocab_size=260, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16,
        linear_value_head_dim=16, layer_types=['linear_attention', 'full_attention'],
        rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0,
                         'partial_rotary_factor': 1.0, 'mrope_section': [3, 3, 2], 'mrope_interleaved': True},
        pad_token_id=0, eos_token_id=1, use_cache=False)


def tokenizer_for(args):
    if args.smoke:
        from .formatting import ByteTokenizer
        return ByteTokenizer()
    from transformers import AutoTokenizer
    source = args.resume if args.resume and (args.resume / 'tokenizer_config.json').exists() else args.model
    tokenizer = AutoTokenizer.from_pretrained(source, revision=args.model_revision,
                                               local_files_only=args.offline, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = 'left'
    return tokenizer


def lora_targets(model):
    # Include hybrid linear-attention projections and MLPs. Exclude the unused
    # visual encoder, vocabulary head and multi-token-prediction modules.
    targets = [name for name, module in model.named_modules()
               if isinstance(module, torch.nn.Linear) and '.layers.' in name
               and not any(part in name for part in ('visual', 'vision', 'mtp', 'lm_head'))]
    if not targets:
        raise ValueError('No language decoder Linear modules found for LoRA')
    return targets


def load_model(args, device):
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration
    if args.smoke:
        model = Qwen3_5ForCausalLM(tiny_config())
    else:
        # Use the checkpoint's native multimodal class. Vision weights stay
        # frozen; text-only inputs never execute its encoder.
        model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model, revision=args.model_revision, local_files_only=args.offline,
            trust_remote_code=False, dtype=torch.bfloat16 if args.dtype == 'bf16' else torch.float32,
            attn_implementation=args.attn_implementation, output_loading_info=True)
        if info.get('missing_keys') or info.get('mismatched_keys'):
            raise ValueError(f'Base checkpoint did not load completely: {info}')
    model.config.use_cache = False
    targets = lora_targets(model)
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=targets, bias='none', task_type='CAUSAL_LM'))
    if args.gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if args.resume:
        from safetensors.torch import load_file
        state = load_file(str(args.resume / 'adapter_model.safetensors'))
        expected = get_peft_model_state_dict(model)
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        mismatched = sorted(k for k in set(state) & set(expected)
                            if state[k].shape != expected[k].shape)
        if missing or unexpected or mismatched:
            raise ValueError(f'Incomplete or incompatible adapter: missing={missing}, '
                             f'unexpected={unexpected}, mismatched_shapes={mismatched}')
        result = set_peft_model_state_dict(model, state)
        if result.unexpected_keys:
            raise ValueError(f'Unexpected adapter parameters: {result.unexpected_keys}')
    model.to(device)
    if any(p.requires_grad for name, p in model.named_parameters() if 'visual' in name or 'vision' in name):
        raise AssertionError('visual encoder must remain frozen')
    return model
