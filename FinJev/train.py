#!/usr/bin/env python3
"""FinJev Qwen3.5-9B LoRA trainer. Random tiny-model tests use --smoke.

Each requested field gets a separate causal forward pass over the full schema.
Observation counts normalize targets inside one case, not its global weight.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from training.data import CachedCases, CaseCollator, file_hash, load_mix, prepare_cache, tokenizer_hash
from training.losses import case_weighted_loss
from training.metrics import binary_metrics
from training.modeling import MODEL, REVISION, load_model, tokenizer_for


def arguments(argv=None):
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument('--config', type=Path)
    pre, _ = preliminary.parse_known_args(argv)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path)
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--model', default=MODEL)
    p.add_argument('--model-revision', default=REVISION)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=2, help='cases per GPU, before field expansion')
    p.add_argument('--grad-accum', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=.01)
    p.add_argument('--warmup-ratio', type=float, default=.03)
    p.add_argument('--lora-r', type=int, default=16)
    p.add_argument('--lora-alpha', type=int, default=32)
    p.add_argument('--lora-dropout', type=float, default=.05)
    p.add_argument('--brier-weight', type=float, default=.5)
    p.add_argument('--rps-weight', type=float, default=.5)
    p.add_argument('--kl-weight', type=float, default=.02)
    p.add_argument('--q-weight', type=float, default=1.0)
    p.add_argument('--severity-weight', type=float, default=1.0)
    p.add_argument('--aux-weight', type=float, default=1.0)
    p.add_argument('--max-length', type=int, default=4096)
    p.add_argument('--device', choices=['cpu', 'cuda'])
    p.add_argument('--dtype', choices=['fp32', 'bf16'])
    p.add_argument('--attn-implementation', default='sdpa')
    p.add_argument('--gradient-checkpointing', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--eval-every', type=int, default=500)
    p.add_argument('--save-every', type=int, default=500)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--cache-dir', type=Path)
    p.add_argument('--resume', type=Path, help='trusted local checkpoint made by this trainer')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--evaluate-only', action='store_true')
    p.add_argument('--eval-file', default='select.jsonl.gz')
    p.add_argument('--max-steps', type=int)
    p.add_argument('--stop-after-steps', type=int, help='graceful checkpoint-boundary interruption, also used by tests')
    p.add_argument('--offline', action='store_true')
    p.add_argument('--smoke', action='store_true', help='random 38k-parameter hybrid Qwen, never the 9B weights')
    if pre.config:
        config = json.loads(pre.config.read_text())
        allowed = {a.dest for a in p._actions}
        if set(config) - allowed:
            p.error(f'unknown configuration keys: {sorted(set(config)-allowed)}')
        p.set_defaults(**config)
    args = p.parse_args(argv)
    for key in ('data_dir', 'out', 'cache_dir', 'resume'):
        if getattr(args, key) is not None:
            setattr(args, key, Path(getattr(args, key)).resolve())
    if args.data_dir is None or args.out is None:
        p.error('--data-dir and --out are required')
    args.device = args.device or ('cpu' if args.smoke else 'cuda')
    args.dtype = args.dtype or ('fp32' if args.smoke else 'bf16')
    args.cache_dir = args.cache_dir or args.data_dir / 'token_cache'
    for key in ('epochs', 'batch_size', 'grad_accum', 'max_length', 'lora_r', 'lora_alpha', 'log_every'):
        if getattr(args, key) <= 0:
            p.error(f'{key} must be positive')
    for key in ('lr', 'weight_decay', 'brier_weight', 'rps_weight', 'kl_weight', 'q_weight', 'severity_weight', 'aux_weight'):
        if getattr(args, key) < 0 or (key == 'lr' and not getattr(args, key)):
            p.error(f'invalid {key}')
    if not 0 <= args.warmup_ratio < 1 or not 0 <= args.lora_dropout < 1:
        p.error('invalid warmup ratio or dropout')
    if args.evaluate_only and not args.resume:
        p.error('--evaluate-only requires --resume')
    if args.evaluate_only and args.prepare_only:
        p.error('--evaluate-only and --prepare-only are mutually exclusive')
    if args.max_steps is not None and args.max_steps < 1:
        p.error('--max-steps must be positive')
    return args


def distributed(args):
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank, local = int(os.environ.get('RANK', '0')), int(os.environ.get('LOCAL_RANK', '0'))
    if args.device == 'cuda' and not args.prepare_only:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable; use --smoke --device cpu for offline tests')
        torch.cuda.set_device(local)
        device = torch.device('cuda', local)
    else:
        device = torch.device('cpu')
    if args.dtype == 'bf16' and not args.prepare_only and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('bf16 requires a supported GPU, such as the planned A40')
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    if args.smoke:
        torch.set_num_threads(1)
    return rank, world, device


def barrier(world):
    if world > 1:
        dist.barrier()


def unwrap(model):
    return model.module if hasattr(model, 'module') else model


def config_for(args, manifest_hash, token_hash, world):
    ignored = {'config', 'out', 'resume', 'cache_dir', 'data_dir', 'prepare_only', 'evaluate_only',
               'stop_after_steps', 'workers', 'log_every', 'offline'}
    value = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ignored}
    value.update(manifest_sha256=manifest_hash, tokenizer_sha256=token_hash, world_size=world,
                 trainer_version='finjev-field-lora-v1.1',
                 code_sha256={str(p.relative_to(Path(__file__).parent)): file_hash(p)
                              for p in [Path(__file__)] + sorted((Path(__file__).parent / 'training').glob('*.py'))},
                 libraries={name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'peft')})
    return value


def move_inputs(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch['inputs'].items()}


def forward(model, inputs):
    return model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]


def evaluate(model, dataset, collator, args, rank, world, device):
    indices = list(range(rank, len(dataset), world))
    loader = DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=args.batch_size,
                        collate_fn=collator, num_workers=0,
                        generator=torch.Generator().manual_seed(args.seed + 913))
    base = unwrap(model)
    was_training = base.training
    base.eval()
    results = []
    with torch.no_grad():
        for batch in loader:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.dtype == 'bf16'):
                logits = forward(base, move_inputs(batch, device))
            predictions = [{} for _ in batch['cases']]
            for i, (field, case) in enumerate(zip(batch['fields'], batch['case_indices'])):
                p = logits[i, field['option_ids']].float().softmax(-1).cpu().tolist()
                predictions[case][field['name']] = p
            results.extend({'set': c['set'], 'id': c['id'], 'y': c['outcome_y'], 'p': p}
                           for c, p in zip(batch['cases'], predictions))
    base.train(was_training)
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, results)
        results = [row for part in gathered for row in part]
    metrics = {}
    for field, weight in (('q', args.q_weight), ('severity', args.severity_weight)):
        if not weight:
            continue
        usable = [r for r in results if field in r['p']]
        if usable:
            probs = [r['p'][field][0] if field == 'q' else
                     sum(i * p for i, p in enumerate(r['p'][field])) / (len(r['p'][field])-1)
                     for r in usable]
            computed = binary_metrics([r['y'] for r in usable], probs)
            # Expected ordinal level is a ranking score, not a default probability.
            metrics[field] = computed if field == 'q' else {k: computed[k] for k in ('n', 'bad_rate', 'auc')}
    primary = 'q' if 'q' in metrics else 'severity'
    if primary not in metrics or metrics[primary]['auc'] is None:
        raise ValueError('checkpoint selection requires both classes and a risk field')
    return {'primary': primary, 'auc': metrics[primary]['auc'], 'fields': metrics}, results


def save_checkpoint(model, optimizer, scheduler, args, config, state, rank, world, tokenizer):
    path = args.out / f'checkpoint-{state["global_step"]:08d}'
    stage = args.out / f'.checkpoint-{state["global_step"]:08d}.partial'
    if rank == 0:
        if path.exists():
            raise FileExistsError(f'checkpoint already exists: {path}')
        if stage.exists():
            stage.rename(stage.with_name(stage.name + f'.abandoned-{time.time_ns()}'))
        stage.mkdir()
    barrier(world)
    rng = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
           'cuda': torch.cuda.get_rng_state_all() if args.device == 'cuda' else None}
    torch.save(rng, stage / f'rng-rank-{rank}.pt')
    if rank == 0:
        unwrap(model).save_pretrained(stage, safe_serialization=True, save_embedding_layers=False)
        tokenizer.save_pretrained(stage)
        torch.save({'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict()}, stage / 'training_state.pt')
        (stage / 'run_config.json').write_text(json.dumps(config, indent=2))
        (stage / 'progress.json').write_text(json.dumps(state, indent=2))
    barrier(world)
    if rank == 0:
        stage.replace(path)
        (args.out / 'latest_checkpoint.json').write_text(json.dumps({'checkpoint': str(path)}))
    barrier(world)
    return path


def run(args):
    rank, world, device = distributed(args)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    manifest = load_mix(args.data_dir, args.smoke)
    manifest_hash = file_hash(args.data_dir / 'MANIFEST.json')
    weights = {'q': args.q_weight, 'severity': args.severity_weight, 'aux': args.aux_weight}
    tokenizer = tokenizer_for(args)
    token_hash = tokenizer_hash(tokenizer)
    config = config_for(args, manifest_hash, token_hash, world)
    if args.resume:
        if args.resume.parent != args.out:
            raise ValueError('resume output directory must be the checkpoint parent run directory')
        saved_config = json.loads((args.resume / 'run_config.json').read_text())
        if saved_config != config:
            changed = [k for k in set(config) | set(saved_config) if config.get(k) != saved_config.get(k)]
            if args.evaluate_only:
                changed = [k for k in changed if k not in {'eval_file', 'epochs', 'max_steps', 'device', 'dtype',
                                                         'batch_size', 'grad_accum', 'eval_every', 'save_every',
                                                         'world_size'}]
            if changed:
                raise ValueError(f'resume configuration changed: {sorted(changed)}')
    if rank == 0:
        if args.out.exists() and any(args.out.iterdir()) and not args.resume:
            raise FileExistsError(f'Refusing to overwrite run output: {args.out}')
        if args.resume and not args.out.exists():
            raise ValueError('resume must use the existing run output directory')
        args.out.mkdir(parents=True, exist_ok=True)
        config_name = f'evaluation_config.{Path(args.eval_file).stem}.json' if args.evaluate_only else 'run_config.json'
        (args.out / config_name).write_text(json.dumps(config, indent=2))
    barrier(world)
    if not args.evaluate_only and args.epochs > len(manifest['epochs']):
        raise ValueError('generate a fresh data file for every requested epoch; do not recycle epoch 0')
    files = [] if args.evaluate_only else [f'train_e{i}.jsonl.gz' for i in range(args.epochs)]
    if args.eval_file not in manifest['files']:
        raise ValueError(f'missing evaluation file in manifest: {args.eval_file}')
    cache_info = {}
    if rank == 0:
        for name in files + [args.eval_file]:
            path, meta = prepare_cache(args.data_dir / name, manifest['files'][name]['sha256'],
                                       args.cache_dir, tokenizer, token_hash, args.max_length, weights,
                                       training=name in files)
            cache_info[name] = {'path': str(path), 'meta': meta}
        cache_manifest_name = f'cache_manifest.evaluate.{Path(args.eval_file).stem}.json' if args.evaluate_only else 'cache_manifest.json'
        (args.out / cache_manifest_name).write_text(json.dumps(cache_info, indent=2))
    barrier(world)
    cache_manifest_name = f'cache_manifest.evaluate.{Path(args.eval_file).stem}.json' if args.evaluate_only else 'cache_manifest.json'
    cache_info = json.loads((args.out / cache_manifest_name).read_text())
    if args.prepare_only:
        if rank == 0:
            print('DATA_PREPARED', args.out / 'cache_manifest.json', flush=True)
        return
    # Model initialization is isolated from token-cache and DataLoader RNG use.
    torch.manual_seed(args.seed)
    model = load_model(args, device)
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index] if device.type == 'cuda' else None,
            find_unused_parameters=False)
    torch.manual_seed(args.seed + rank)
    evaluation = CachedCases(cache_info[args.eval_file]['path'], cache_info[args.eval_file]['meta']['cases'])
    collator = CaseCollator(tokenizer.pad_token_id)
    if args.evaluate_only:
        metrics, predictions = evaluate(model, evaluation, collator, args, rank, world, device)
        if rank == 0:
            (args.out / f'evaluation.{Path(args.eval_file).stem}.json').write_text(json.dumps(metrics, indent=2))
            with (args.out / f'predictions.{Path(args.eval_file).stem}.jsonl').open('w') as fh:
                for row in predictions:
                    fh.write(json.dumps(row) + '\n')
            print('EVALUATED', json.dumps(metrics), flush=True)
        return
    if not args.resume:
        baseline, _ = evaluate(model, evaluation, collator, args, rank, world, device)
        if rank == 0:
            (args.out / 'base_metrics.json').write_text(json.dumps(baseline, indent=2))
            print('BASELINE_SAME_ENCODING', json.dumps(baseline), flush=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = []
    for name in files:
        local_cases = cache_info[name]['meta']['cases'] // world if world > 1 else cache_info[name]['meta']['cases']
        if not local_cases:
            raise ValueError('too few cases for this world size')
        steps_per_epoch.append(math.ceil(local_cases / (args.batch_size * args.grad_accum)))
    total_steps = min(sum(steps_per_epoch), args.max_steps) if args.max_steps else sum(steps_per_epoch)
    warmup = int(total_steps * args.warmup_ratio)
    def lr_factor(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
        return .5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    state = {'epoch': 0, 'next_batch': 0, 'global_step': 0, 'best_auc': -1.0}
    if args.resume:
        state = json.loads((args.resume / 'progress.json').read_text())
        saved = torch.load(args.resume / 'training_state.pt', map_location=device, weights_only=False)
        optimizer.load_state_dict(saved['optimizer']); scheduler.load_state_dict(saved['scheduler'])
        rng = torch.load(args.resume / f'rng-rank-{rank}.pt', map_location='cpu', weights_only=False)
        random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch'])
        if rng['cuda'] is not None:
            torch.cuda.set_rng_state_all(rng['cuda'])
    stopping = [False]
    def request_stop(*_):
        stopping[0] = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    model.train(); optimizer.zero_grad(set_to_none=True)
    last_checkpoint = str(args.resume) if args.resume else None
    finished = state['global_step'] >= total_steps
    component_names = getattr(case_weighted_loss, 'component_names', ())
    use_reference = args.kl_weight or getattr(case_weighted_loss, 'requires_reference', False)
    for epoch in range(state['epoch'], args.epochs):
        if finished:
            break
        entry = cache_info[files[epoch]]
        dataset = CachedCases(entry['path'], entry['meta']['cases'])
        sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True,
                                     seed=args.seed, drop_last=world > 1)
        sampler.set_epoch(epoch)
        loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, collate_fn=collator,
                            num_workers=args.workers, generator=torch.Generator().manual_seed(args.seed + epoch))
        start = state['next_batch'] if state['epoch'] == epoch else 0
        step_loss = 0.0
        component_sums = torch.zeros(len(component_names), device=device) if component_names else None
        logging_options = {'component_sums': component_sums} if component_names else {}
        for batch_number, batch in enumerate(loader):
            if batch_number < start:
                continue
            window_start = (batch_number // args.grad_accum) * args.grad_accum
            window_cases = min(args.grad_accum * args.batch_size, len(sampler) - window_start * args.batch_size)
            synchronize = (batch_number + 1) % args.grad_accum == 0 or batch_number + 1 == len(loader)
            sync = contextlib.nullcontext() if synchronize or world == 1 else model.no_sync()
            inputs = move_inputs(batch, device)
            with sync:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.dtype == 'bf16'):
                    reference = None
                    if use_reference:
                        base = unwrap(model)
                        base.eval()
                        with torch.no_grad(), base.disable_adapter():
                            reference = forward(base, inputs).detach()
                        base.train()
                    logits = forward(model, inputs)
                    loss = case_weighted_loss(logits, batch['fields'], reference_logits=reference,
                                              brier_weight=args.brier_weight, rps_weight=args.rps_weight,
                                              kl_weight=args.kl_weight, **logging_options) / window_cases
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite training loss')
                loss.backward()
            step_loss += float(loss.detach())
            if not synchronize:
                continue
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            state.update(epoch=epoch, next_batch=batch_number + 1, global_step=state['global_step'] + 1)
            if state['next_batch'] == len(loader):
                state.update(epoch=epoch + 1, next_batch=0)
            stop = torch.tensor(int(stopping[0] or bool(args.stop_after_steps and state['global_step'] >= args.stop_after_steps)), device=device)
            if world > 1:
                dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            stopping[0] = bool(stop.item())
            finished = state['global_step'] >= total_steps
            do_eval = finished or bool(args.eval_every and state['global_step'] % args.eval_every == 0)
            metrics = None
            improved = False
            if do_eval:
                metrics, _ = evaluate(model, evaluation, collator, args, rank, world, device)
                improved = metrics['auc'] > state['best_auc']
                if improved:
                    state['best_auc'] = metrics['auc']
            do_save = finished or bool(stop.item()) or improved or bool(args.save_every and state['global_step'] % args.save_every == 0)
            if do_save:
                path = save_checkpoint(model, optimizer, scheduler, args, config, state, rank, world, tokenizer)
                last_checkpoint = str(path)
                if rank == 0 and improved:
                    (args.out / 'best_checkpoint.json').write_text(json.dumps({'checkpoint': str(path), 'auc': state['best_auc']}))
            if state['global_step'] % args.log_every == 0 or metrics or stop.item():
                values = torch.tensor([step_loss], device=device)
                if component_sums is not None:
                    values = torch.cat((values, component_sums / window_cases))
                if world > 1:
                    dist.all_reduce(values)
                    values /= world
                total, *components = values.tolist()
                row = {'step': state['global_step'], 'epoch': epoch, 'case_mean_loss': total,
                       'lr': scheduler.get_last_lr()[0], 'gradient_norm': float(norm), 'selection': metrics}
                if component_sums is not None:
                    if not math.isclose(math.fsum(components), total, rel_tol=1e-5, abs_tol=1e-6):
                        raise FloatingPointError('logged loss components do not sum to the training loss')
                    row['loss_components'] = dict(zip(component_names, components))
                if rank == 0:
                    with (args.out / 'metrics.jsonl').open('a') as fh:
                        fh.write(json.dumps(row) + '\n')
                    print('TRAIN', json.dumps(row), flush=True)
            step_loss = 0.0
            if component_sums is not None:
                component_sums.zero_()
            if finished or stop.item():
                break
        if finished or stopping[0] or (args.stop_after_steps and state['global_step'] >= args.stop_after_steps):
            break
    if rank == 0:
        tokenizer.save_pretrained(args.out / 'tokenizer')
        result = {'status': 'complete' if finished else 'stopped', 'smoke': args.smoke,
                  'global_step': state['global_step'], 'checkpoint': last_checkpoint,
                  'trainable_parameters': sum(p.numel() for p in trainable), 'world_size': world}
        (args.out / 'RUN_STATUS.json').write_text(json.dumps(result, indent=2))
        print('RUN_STATUS', json.dumps(result), flush=True)
    barrier(world)


def main(argv=None):
    args = arguments(argv)
    try:
        run(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
