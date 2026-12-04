"""Resolve benchmark paths recorded before the workspace was reorganized."""

from pathlib import Path


def workspace_path(repo, path):
    repo = Path(repo).resolve()
    path = Path(path)
    if path.is_absolute():
        if not path.is_relative_to(repo):
            return path
        path = path.relative_to(repo)
    if path.parts and path.parts[0] in {'FinBenRisk', 'JevFinBench'}:
        if (repo / 'FinJev' / path.parts[0]).is_dir():
            return repo / 'FinJev' / path
    return repo / path
