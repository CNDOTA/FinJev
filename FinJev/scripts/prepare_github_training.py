"""Assemble the current training view from the repository's train and selection files."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


REPO = Path(__file__).resolve().parents[2]


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(dataset, output):
    train_dir = dataset / 'train/latest'
    selector = dataset / 'selection/latest'
    source_manifest = train_dir / 'MANIFEST.json'
    manifest = json.loads(source_manifest.read_text())
    evaluation = manifest['multisource_selection']['file']
    training = [f'train_e{epoch}.jsonl.gz' for epoch in manifest['epochs']]
    files = {name: train_dir / name for name in training}
    files[evaluation] = selector / evaluation
    expected = {name: manifest['files'][name]['sha256'] for name in files}
    expected['MANIFEST.json'] = checksum(source_manifest)
    files['MANIFEST.json'] = source_manifest
    for name, path in files.items():
        if checksum(path) != expected[name]:
            raise ValueError(f'Dataset file differs from the release manifest: {path}')

    if output.exists():
        if all((output / name).is_file() and checksum(output / name) == digest
               for name, digest in expected.items()):
            return
        raise FileExistsError(f'Training directory already contains a different dataset: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f'.{output.name}.', dir=output.parent) as work:
        staging = Path(work) / 'data'
        staging.mkdir()
        for name, path in files.items():
            shutil.copyfile(path, staging / name)
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=REPO / 'dataset')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.dataset.resolve(), args.out.resolve())
    print(args.out.resolve())


if __name__ == '__main__':
    main()
