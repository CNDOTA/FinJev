"""Run and score the frozen JevFinBench paper release."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import pyarrow.parquet as pq

from FinJev.JevFinBench.metrics import binary_scores, ordinal_scores

SPLITS = ("binary", "ordered", "ood")
CLEF = Path(__file__).resolve().parents[1] / "experiments/clef_flash/CLEF_REFERENCE.json"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def task_file_rows(bundle, entries, split):
    gold = split.endswith("_gold")
    split = split.removesuffix("_gold")
    columns = ["id", "task", "source", "question_key", "benchmark_split"]
    columns.extend(["weight", "observations_json"] if gold else ["request_json"])
    result = []
    for name, entry in entries.items():
        expected = entry["by_split"].get(split, 0)
        if not expected:
            continue
        if not name.isidentifier():
            raise ValueError(f"Invalid benchmark task file name: {name}")
        number = entry.get("task_number")
        if number is not None and not (number.isascii() and number.removeprefix("O").isdecimal()):
            raise ValueError(f"Invalid task number for {name}")
        filename = f"{number}_{name}.parquet" if number is not None else f"{name}.parquet"
        relative_path = Path("data") / filename
        if entry["path"] != relative_path.as_posix():
            raise ValueError(f"Unexpected path for {name}")
        path = bundle / relative_path
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Benchmark fingerprint differs: {name}")
        table = pq.ParquetFile(path).read(columns=columns)
        selected = []
        for row in table.to_pylist():
            if row["benchmark_split"] == split:
                if row["task"] != entry["task"]:
                    raise ValueError(f"Unexpected task in {name}")
                del row["benchmark_split"]
                selected.append(row)
        if table.num_rows != entry["rows"] or len(selected) != expected:
            raise ValueError(f"Unexpected row count in {name}")
        result.extend(selected)
    return result


def rows(bundle, split):
    manifest = read_json(bundle / "BENCHMARK.json")
    if manifest.get("layout") == "per_task":
        result = task_file_rows(bundle, manifest["files"], split)
    else:
        entry = manifest["files"][split]
        path = bundle / "data" / f"{split}.parquet"
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Benchmark fingerprint differs: {split}")
        result = pq.ParquetFile(path).read().to_pylist()
        if len(result) != entry["rows"]:
            raise ValueError(f"Unexpected row count in {split}")
    if len({row["id"] for row in result}) != len(result):
        raise ValueError(f"Wrong or duplicate cases in {split}")
    return result


def validate_predictions(raw):
    predictions = {}
    for line in raw:
        record = json.loads(line)
        key = record["id"]
        probability = np.asarray(record["probabilities"], dtype=float)
        if (key in predictions or probability.ndim != 1 or probability.size < 2
                or not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any()
                or not np.isclose(probability.sum(), 1, atol=1e-6, rtol=0)):
            raise ValueError("Duplicate ID or invalid probability vector")
        predictions[key] = probability
    return predictions


def aggregate(metrics):
    metrics = list(metrics)
    return {
        key: mean(values) if (values := [m[key] for m in metrics if m.get(key) is not None]) else None
        for key in dict.fromkeys(key for m in metrics for key in m)
    }


def recall(probability, positive, negative, budget):
    if not (positive.sum() and negative.sum()):
        return None
    order = np.argsort(-probability, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(probability[order])) + 1]
    mass = np.add.reduceat((positive + negative)[order], starts)
    hits = np.add.reduceat(positive[order], starts)
    used = mass.cumsum() - mass
    fraction = np.clip((budget * mass.sum() - used) / mass, 0, 1)
    return float((hits * fraction).sum() / positive.sum())


def score_binary(source_rows):
    probability, positive, negative = np.array(source_rows, dtype=float).T
    result = binary_scores(probability, positive, negative)
    metrics = ("auc", "average_precision", "brier", "nll", "ece_15bin_uncalibrated")
    return {**{key: result[key] for key in metrics},
            "recall_at_5pct": recall(probability, positive, negative, .05),
            "recall_at_10pct": recall(probability, positive, negative, .10)}


def score(bundle, split, path):
    gold = rows(bundle, f"{split}_gold")
    with path.open() as stream:
        predictions = validate_predictions(stream)
    if set(predictions) != {row["id"] for row in gold}:
        raise ValueError("Predictions must cover exactly the labeled IDs")
    by_source = defaultdict(list)
    ordered = split == "ordered"
    for row in gold:
        p = predictions[row["id"]]
        observations = json.loads(row["observations_json"])
        w = row["weight"]
        if ordered:
            expected_size = 6 if row["task"] == "corporate_rating" else 4
            if p.size != expected_size:
                raise ValueError(f"Expected {expected_size} ordered options for {row['task']}")
            values = (p, [{**o, "count": w * o["count"]} for o in observations])
        else:
            if p.size != 2:
                raise ValueError("Expected a binary Yes/No probability pair")
            masses = [w * sum(o["count"] for o in observations if o["value"] == y) for y in (1, 0)]
            values = (p[0], *masses)
        by_source[row["task"],row["source"]].append(values)
    by_task = defaultdict(list)
    for (task, _), cases in by_source.items():
        result = ordinal_scores(cases) if ordered else score_binary(cases)
        if ordered:
            result = {key: result[key] for key in
                      ("interval_nll","exact_accuracy","exact_normalized_rps","exact_normalized_mae")}
        by_task[task].append(result)
    scores = {task: aggregate(sources) for task, sources in by_task.items()}
    if ordered:
        targets = {
            "repayment_severity": aggregate(value for task, value in scores.items() if task != "corporate_rating"),
            "corporate_credit_rating": scores["corporate_rating"],
        }
        return {"tasks": scores, "targets": targets, "macro": aggregate(targets.values())}
    return {"tasks": scores, "macro": aggregate(scores.values())}


def predict(bundle, split, base, model, output, batch_size):
    import torch
    from FinJev.JevFinBench.adapters import Clef
    from FinJev.evaluation.checkpoint import attach_adapter, inspect_checkpoint

    reference = read_json(CLEF)
    entry = {"repo": reference["repo"], "revision": reference["revision"], "loader": "clef",
             "native_code": "joint_schema_model.py",
             "native_code_sha256": reference["files_sha256"]["joint_schema_model.py"]}
    for name,digest in reference["files_sha256"].items():
        if sha256(base/name) != digest:
            raise ValueError(f"The pinned Clef-Flash snapshot differs: {name}")
    receipt = None
    if model is not None:
        manifest = read_json(model/"CHECKPOINT.json")
        for name,digest in manifest["files_sha256"].items():
            if sha256(model/name) != digest:
                raise ValueError(f"FinJev release fingerprint differs: {name}")
        receipt = inspect_checkpoint(model, entry, sha256(model/"MANIFEST.json"), expected_world_size=8)
        if receipt["global_step"] != 11859:
            raise ValueError("Expected the paper checkpoint at step 11859")
    inputs = rows(bundle, split)
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose one sufficiently large CUDA GPU for the released evaluation")
    scorer = Clef(base, entry, torch.float16, 4096)
    if receipt is not None:
        scorer.model = attach_adapter(scorer.model,receipt)
        scorer.text_model = scorer.model.get_base_model().model.language_model
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as stream:
        for start in range(0,len(inputs),batch_size):
            batch = inputs[start:start+batch_size]
            computed = scorer.score([json.loads(row["request_json"]) for row in batch])
            for row,(fields,_) in zip(batch,computed,strict=True):
                stream.write(json.dumps({"id":row["id"],"probabilities":fields[row["question_key"]]},
                                        allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    for name in ("predict","score"):
        command = commands.add_parser(name)
        command.add_argument("--benchmark",type=Path,required=True)
        command.add_argument("--split",choices=SPLITS,required=True)
        command.add_argument("--predictions",type=Path,required=True)
    commands.choices["predict"].add_argument("--base",type=Path,required=True)
    commands.choices["predict"].add_argument("--adapter",type=Path)
    commands.choices["predict"].add_argument("--batch-size",type=int,default=4)
    args=parser.parse_args()
    if args.command=="score":
        print(json.dumps(score(args.benchmark,args.split,args.predictions),indent=2,allow_nan=False))
    else:
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        predict(args.benchmark,args.split,args.base,args.adapter,args.predictions,args.batch_size)


if __name__=="__main__":
    main()
