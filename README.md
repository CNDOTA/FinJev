# FinJev: A System One Model for Multi-Task Financial Risk Scoring

Financial analysts use risk scores to decide which cases to review first and which exceed a review threshold. FinJev takes a financial record and a question specifying the risk to assess. In one forward pass it returns an event probability for a binary question or a probability distribution for an ordered outcome.

<p align="center">
  <a href="#download-jevfinbench"><img src="assets/badges/dataset.svg" alt="Hugging Face dataset download"></a>
  <a href="#download-model-weights"><img src="assets/badges/model.svg" alt="Hugging Face model weights"></a>
  <a href="#results"><img src="assets/badges/results.svg" alt="Benchmark results"></a>
  <a href="#run-evaluation"><img src="assets/badges/evaluation.svg" alt="Evaluation quickstart"></a>
  <a href="#reproduce-training"><img src="assets/badges/training.svg" alt="PyTorch training instructions"></a>
</p>

![Overview of JevFinBench, multi-task fine-tuning, and FinJev results](assets/overview.png)

**JevFinBench** provides a common case-and-question format across credit risk, fraud, financial distress, insurance claims, and money laundering. **FinJev 9B** adapts Clef-Flash jointly across those tasks. On the 30 binary tasks, FinJev raises macro ROC-AUC from **0.6449 to 0.7805** and Recall@10% from **22.52% to 38.49%** compared with its backbone.

## 📚 JevFinBench

| Configuration | Questions | Coverage |
|---|---:|---|
| `binary` | 39,616 | Yes/no event prediction across 30 tasks |
| `ordered` | 7,648 | 7,350 repayment severity questions and 298 corporate credit rating questions |
| `ood` | 4,000 | French motor liability and CardSim payment fraud, 2,000 each |

The main test covers **31 tasks, 39,914 distinct cases, and 47,264 questions**. In ten repayment tasks, the binary and severity questions share cases. French motor liability and CardSim are held out from fine-tuning and checkpoint selection.

![Five risk categories and 17 subcategories in JevFinBench](assets/risk-taxonomy.png)

Each task specifies an event or ordered outcome. Requests follow the Clef schema with `state` and `questions` fields. The benchmark stores the scoring labels separately and retains the original test sampling weights.

### Download JevFinBench

Before using the Fannie Mae loan-level component, obtain access through the [official Fannie Mae Single-Family Loan Performance Data page](https://capitalmarkets.fanniemae.com/credit-risk-transfer/fannie-mae-single-family-loan-performance-data#data-access) and confirm that the applicable terms cover your intended use. Contact Fannie Mae through that page for permission to host or redistribute loan-level records outside the scope of your license.

From the code repository root, install the project dependencies and set `JEVFINBENCH_REPO` to the Hugging Face dataset repository ID in `owner/name` form.

```bash
python -m pip install -r FinJev/requirements-training.txt
JEVFINBENCH_REPO=YOUR_ORG/JevFinBench
hf download "$JEVFINBENCH_REPO" --repo-type dataset --local-dir data/jevfinbench
```

## 🧠 Model

FinJev applies multi-task supervised fine-tuning to [Clef-Flash (9B)](https://huggingface.co/Cloudflare/clef-flash) with LoRA adapters on the language decoder. It uses Clef's native decision head to score the allowed answers. The paper uses the checkpoint at **11,859 optimizer steps**, selected by macro ROC-AUC across validation source families.

| Question type | Output | Supervision |
|---|---|---|
| Binary (`noul`) | Probability that the specified event occurs | Binary cross-entropy and Brier loss |
| Ordered (`score`) | Probabilities over severity or rating levels | Interval NLL for exact or range labels, with ranked probability score (RPS) on exact labels |

A KL penalty anchors candidate probabilities to the frozen backbone during fine-tuning. The default risk score for a binary question is the returned probability of **Yes**.

### Download model weights

FinJev 9B uses the **11,859-step LoRA adapter** in `adapter_model.safetensors` (173 MB) with the pinned Clef-Flash base. Set `FINJEV_MODEL_REPO` to the Hugging Face model repository ID in `owner/name` form. Download the full adapter repository for its configuration, tokenizer, and checkpoint receipt.

```bash
FINJEV_MODEL_REPO=YOUR_ORG/FinJev-9B

hf download Cloudflare/clef-flash \
  --revision fb4417d31c1d0f9e7e77f1141b40aaede7491e00 --local-dir weights/clef-flash
hf download "$FINJEV_MODEL_REPO" --repo-type model --local-dir weights/finjev-9b
```

The weight file's SHA-256 is `b2982c735abe4a7acb41c0bab923cd55652bb25d1aef702e8964db0c74047a8d`. The evaluator checks the adapter receipt and benchmark fingerprints before use.

<a name="results"></a>

## 📊 Results

### Binary tasks

Results are macro-averaged over the 30 tasks after averaging available source scores within each task. R@5% and R@10% measure the share of positive observations captured by reviewing the highest-scored 5% and 10% within each source.

| Model | ROC-AUC&nbsp;↑&nbsp;[95%&nbsp;CI] | AP&nbsp;↑ | Brier&nbsp;↓ | NLL&nbsp;↓ | ECE&nbsp;↓ | R@5%&nbsp;↑ | R@10%&nbsp;↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **FinJev (9B)** | **0.7805**&nbsp;[0.7714,&nbsp;0.7899] | **0.4156** | **0.0689** | **0.2302** | **0.0338** | **26.33%** | **38.49%** |
| Clef-Flash (9B) | 0.6449&nbsp;[0.6334,&nbsp;0.6562] | 0.2171 | 0.2043 | 0.6328 | 0.2526 | 11.94% | 22.52% |
| Perplexity Decider (27B) | 0.6422&nbsp;[0.6295,&nbsp;0.6540] | 0.2204 | 0.1803 | 0.5586 | 0.2420 | 12.85% | 21.17% |
| WeMM-JEV (27B) | 0.6345&nbsp;[0.6221,&nbsp;0.6455] | 0.2203 | 0.2050 | 0.6641 | 0.2615 | 14.33% | 21.32% |
| Clef (27B) | 0.6325&nbsp;[0.6197,&nbsp;0.6442] | 0.2154 | 0.2292 | 0.7270 | 0.2757 | 13.42% | 22.00% |
| Qwen3.5 (9B) | 0.5880&nbsp;[0.5707,&nbsp;0.6036] | 0.2065 | 0.2149 | 0.6199 | 0.3077 | 9.38% | 17.10% |

FinJev improves macro ROC-AUC by **13.56 percentage points** over Clef-Flash (paired 95% CI [12.46, 14.86]). The reliability plots compare returned probabilities with observed event rates overall and in each risk category.

![Event probability reliability plots across the five risk categories and overall](assets/event-calibration.png)

### Ordered outcomes

Interval NLL scores the probability assigned to the observed level or range. Normalized RPS uses exact labels. The ordered macro gives equal weight to repayment severity and corporate credit rating.

| Model | Severity NLL&nbsp;↓ | Severity RPS&nbsp;↓ | Rating NLL&nbsp;↓ | Rating RPS&nbsp;↓ | Macro NLL&nbsp;↓ | Macro RPS&nbsp;↓ |
|---|---:|---:|---:|---:|---:|---:|
| **FinJev (9B)** | **0.2588** | **0.1990** | **1.4093** | **0.1031** | **0.8340** | **0.1511** |
| WeMM-JEV (27B) | 0.5899 | 0.3406 | 1.4882 | 0.1178 | 1.0391 | 0.2292 |
| Perplexity Decider (27B) | 0.5375 | 0.3383 | 1.5359 | 0.1229 | 1.0367 | 0.2306 |
| Clef (27B) | 0.6352 | 0.3491 | 1.4671 | 0.1133 | 1.0512 | 0.2312 |
| Jev-Omni (12B) | 1.1719 | 0.3760 | 1.8201 | 0.1349 | 1.4960 | 0.2554 |
| Qwen3.5 (9B) | 0.5505 | 0.3774 | 1.9779 | 0.1536 | 1.2642 | 0.2655 |
| Clef-Flash (9B) | 0.7226 | 0.4246 | 1.6209 | 0.1325 | 1.1718 | 0.2786 |

### Tabular baselines

XGBoost and LightGBM are fitted per task on the cases sampled for FinJev. TabPFN v2 uses up to 10,000 labeled context rows per task from the same training pool. The models score the same 30 binary tasks and test cases.

| Model | ROC-AUC&nbsp;↑ | AP&nbsp;↑ | Brier&nbsp;↓ | R@5%&nbsp;↑ | R@10%&nbsp;↑ |
|---|---:|---:|---:|---:|---:|
| **FinJev (9B)** | **0.7805** | **0.4156** | **0.0689** | 26.33% | **38.49%** |
| TabPFN v2 | 0.7601 | 0.4062 | 0.0752 | **26.57%** | 36.34% |
| LightGBM | 0.7600 | 0.3844 | 0.0784 | 25.70% | 36.24% |
| XGBoost | 0.7507 | 0.3751 | 0.0822 | 24.73% | 35.03% |

### Held-out sources

| Model | French motor R@5%&nbsp;↑ | French motor R@10%&nbsp;↑ | CardSim R@5%&nbsp;↑ | CardSim R@10%&nbsp;↑ |
|---|---:|---:|---:|---:|
| **FinJev (9B)** | **8.33%** | **15.91%** | **34.00%** | **43.00%** |
| Clef-Flash (9B) | 6.82% | 12.12% | 20.00% | 32.00% |
| Qwen3.5 (9B) | 6.30% | 11.37% | 15.65% | 22.26% |

<a name="run-evaluation"></a>

## 🚀 Run evaluation

Use Python 3.11 and a CUDA build of PyTorch compatible with your driver. The paper's evaluation uses one GPU with enough memory for the FP16 base and decision head.

```bash
BENCH=data/jevfinbench
ADAPTER=weights/finjev-9b

CUDA_VISIBLE_DEVICES=0 python -m FinJev.evaluation.evaluate_release predict \
  --benchmark "$BENCH" --split binary --base weights/clef-flash \
  --adapter "$ADAPTER" --predictions outputs/finjev-binary.jsonl

python -m FinJev.evaluation.evaluate_release score \
  --benchmark "$BENCH" --split binary --predictions outputs/finjev-binary.jsonl
```

Use the same split name for prediction and scoring. Select `ordered` for the severity and rating questions or `ood` for the held-out sources, and use a new predictions path for each run. For backbone evaluation, omit `--adapter`. Prediction records have an ID and a vector of probabilities. Binary vectors use the order `[P(Yes), P(No)]`, and ordered vectors follow the question's criteria.

The evaluator reads both the complete paper bundle and the Hugging Face task-file edition. In the task-file edition, Fannie Mae is an empty placeholder and the evaluator aggregates over the tasks with data in that edition. Its scores use that edition's coverage.

<a name="reproduce-training"></a>

## 🛠️ Reproduce training

The run used BF16, eight GPUs, three epochs of **252,936** sampled cases, a global batch size of 64, and a 4,096-token input limit. The three epochs cover **518,590** distinct cases. A separate set of **13,950** cases from 27 source families is used for checkpoint selection.

Start with the [per-task dataset directory](dataset/by-task). The [original data downloads](dataset/by-task#original-data-downloads) list the providers for all 31 tasks. Download the source data from those providers under their applicable access terms. The assembler verifies the frozen training manifest and loads the three epoch files from `train/latest` and the checkpoint-selection file from `selection/latest`.

```bash
python -m FinJev.scripts.prepare_github_training --dataset /path/to/authorized/dataset \
  --out dataset/runtime/training

torchrun --standalone --nproc-per-node=8 -m FinJev.experiments.clef_flash.train_clef \
  --config FinJev/configs/finjev_9b_8gpu.json \
  --clef-model-dir weights/clef-flash
```

See [TRAINING_CODE.json](TRAINING_CODE.json) for the source hashes and training-manifest fingerprint recorded for the paper checkpoint.
