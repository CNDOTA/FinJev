"""Run the next FinJev protocol with equal-weight source-family AUC selection."""
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'FinJev'))
import train
from training.metrics import binary_metrics
from FinJev.scripts.train_with_retention import save_with_retention


def summarize_risk(predictions, metadata):
    buckets = defaultdict(list)
    for row in predictions:
        family = metadata['source_families'][row['set']]
        buckets[family].append((row['y'], row['p']['q'][0]))
    if buckets.keys() != metadata['per_family'].keys() or len(predictions) != metadata['cases']:
        raise ValueError('selection results do not cover the frozen source families and cases')
    family_scores = {}
    for family, observations in sorted(buckets.items()):
        labels, probabilities = zip(*observations)
        if [labels.count(0), labels.count(1)] != metadata['per_family'][family]['sample']:
            raise ValueError(f'wrong selection class counts for {family}')
        scores = binary_metrics(labels, probabilities)
        if scores['auc'] is None:
            raise ValueError(f'undefined selection AUC for {family}')
        family_scores[family] = scores
    return {
        'primary': 'macro_family_roc_auc',
        'auc': sum(scores['auc'] for scores in family_scores.values()) / len(family_scores),
        'per_family': family_scores,
    }


def main(argv=None):
    args = train.arguments(argv)
    manifest = json.loads((args.data_dir / 'MANIFEST.json').read_text())
    metadata = manifest['multisource_selection']
    if args.eval_file != metadata['file'] and not (args.evaluate_only and args.eval_file == 'select.jsonl.gz'):
        raise ValueError('training must use the frozen multisource selector')
    if manifest['files'][metadata['file']]['sha256'] != metadata['sha256']:
        raise ValueError('selection hash differs from the frozen mix')
    evaluate = train.evaluate
    config_for = train.config_for

    def evaluate_with_macro(*inputs, **keywords):
        pooled, predictions = evaluate(*inputs, **keywords)
        if args.eval_file != metadata['file']:
            return pooled, predictions
        return {**summarize_risk(predictions, metadata), 'pooled_diagnostics': pooled}, predictions

    def config_with_selector(*inputs, **keywords):
        config = config_for(*inputs, **keywords)
        config['selection_runner_sha256'] = train.file_hash(Path(__file__))
        return config

    train.evaluate = evaluate_with_macro
    train.config_for = config_with_selector
    train.save_checkpoint = save_with_retention
    try:
        train.run(args)
    finally:
        if train.dist.is_initialized():
            train.dist.destroy_process_group()


if __name__ == '__main__':
    main()
