"""Run the frozen trainer with an operational cap of three complete checkpoints."""
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train

LIMIT = 3
CHECKPOINT_NAME = re.compile(r'checkpoint-[0-9]{8}')


def prune_checkpoints(run_dir, latest, best_path, config):
    complete = []
    for path in run_dir.iterdir():
        if path.is_symlink() or not path.is_dir() or not CHECKPOINT_NAME.fullmatch(path.name):
            continue
        config_path = path / 'run_config.json'
        if not config_path.is_file() or not (path / 'training_state.pt').is_file():
            continue
        if json.loads(config_path.read_text()) == config:
            complete.append(path)
    keep = {latest}
    if best_path is not None:
        keep.add(best_path)
    if not keep <= set(complete):
        raise ValueError('latest or best checkpoint is missing from this run')
    for path in sorted(complete, reverse=True):
        if len(keep) == LIMIT:
            break
        keep.add(path)
    for path in sorted(set(complete) - keep):
        shutil.rmtree(path)
        print(f'CHECKPOINT_PRUNED {path.name}', flush=True)
    print(f'CHECKPOINT_RETENTION limit={LIMIT} retained={len(keep)} '
          f'latest={latest.name} best={best_path.name if best_path else "none"}', flush=True)


original_save_checkpoint = train.save_checkpoint


def save_with_retention(model, optimizer, scheduler, args, config, state, rank, world, tokenizer):
    latest = original_save_checkpoint(model, optimizer, scheduler, args, config, state, rank, world, tokenizer)
    if rank == 0:
        # Commit an improved best pointer atomically before pruning its former
        # target. The trainer will then write the same pointer on return.
        best_pointer = args.out / 'best_checkpoint.json'
        best = json.loads(best_pointer.read_text()) if best_pointer.exists() else None
        if state['best_auc'] > (best['auc'] if best else -1.0):
            best = {'checkpoint': str(latest), 'auc': state['best_auc']}
            pending = best_pointer.with_suffix('.partial')
            pending.write_text(json.dumps(best))
            pending.replace(best_pointer)
        prune_checkpoints(args.out, latest, Path(best['checkpoint']) if best else None, config)
    train.barrier(world)
    return latest


if __name__ == '__main__':
    train.save_checkpoint = save_with_retention
    train.main()
