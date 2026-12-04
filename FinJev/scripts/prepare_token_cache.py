"""Prepare one training-file cache using the backend's production encoding."""

from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

from FinJev.scripts import train_multisource


def main():
    backend, model_dir, filename, config = sys.argv[1:]
    if filename not in ('train_e0.jsonl.gz', 'train_e1.jsonl.gz',
                        'train_e2.jsonl.gz', 'select_multisource.jsonl.gz'):
        raise ValueError(f'Unexpected data file: {filename}')
    train = train_multisource.train
    flags = ['--config', config]
    if backend == 'qwen':
        flags.extend(['--model', model_dir])
    args = train.arguments(flags)
    from training import data

    def prepare(tokenizer):
        manifest = data.load_mix(args.data_dir)
        weights = {'q': args.q_weight, 'severity': args.severity_weight, 'aux': args.aux_weight}
        _, info = data.prepare_cache(
            args.data_dir / filename, manifest['files'][filename]['sha256'],
            args.cache_dir, tokenizer, data.tokenizer_hash(tokenizer), args.max_length,
            weights, filename.startswith('train_'),
        )
        expected = (manifest['epochs'][filename[7]]['n'] if filename.startswith('train_')
                    else manifest['multisource_selection']['cases'])
        if info['cases'] != expected:
            raise ValueError(f'Unexpected cache size for {filename}')
        print('CACHE_READY', backend, filename, info['cases'], flush=True)

    if backend == 'qwen':
        prepare(train.tokenizer_for(args))
        return
    if backend != 'clef':
        raise ValueError(f'Unknown backend: {backend}')
    from FinJev.experiments.clef_flash import train_clef as clef
    from transformers import AutoTokenizer
    import json

    path = Path(model_dir)
    reference = json.loads(clef.REFERENCE.read_text())
    for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'config.json'):
        if data.file_hash(path / name) != reference['files_sha256'][name]:
            raise ValueError(f'Pinned Clef asset differs: {name}')
    native = clef.native_release(path, reference)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = 'right'
    version = f'clef-flash-native-{data.file_hash(clef.__file__)}-{data.file_hash(clef.REFERENCE)}'
    with (
        patch.object(clef.formatting, 'encode_field', clef.option_columns),
        patch.object(data, 'prepare_case', partial(clef.prepare_case, native)),
        patch.object(data, 'ENCODING_VERSION', version),
    ):
        prepare(tokenizer)


if __name__ == '__main__':
    main()
