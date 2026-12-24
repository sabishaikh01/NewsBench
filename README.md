# NewsBench

[**Try the live demo on Hugging Face**](https://huggingface.co/spaces/Sabiullhassan/newsbench-demo)

NewsBench classifies English articles as **World, Sports, Business or Sci/Tech** and serves a calibrated ONNX classifier through FastAPI.
The published [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) benchmark covers **eight fitted models**.
They are TF-IDF with logistic regression, Text CNN, fine-tuned BERT, LoRA BERT,
the distilled student, DistilBERT and DeBERTa-v3-small with LoRA, and MiniLM
with logistic regression (`embed_lr`). A separate [LLM evaluation](#standalone-llm-baselines)
tested Qwen with zero and four examples per prompt on the same validation and test sets.

![NewsBench showing the topic prediction and confidence for a sample technology headline](docs/classifier.png)

DistilBERT averaged **0.9338 macro-F1 on AG News** and **0.7967 on HuffPost**.
The TF-IDF classifier served by the app scored 0.9221 and 0.7132 respectively.
See the [3-seed results](#3-seed-results), [robustness comparison](#robustness)
and [model card](reports/full/MODEL_CARD.md).

## Start here

Run commands from the folder containing this README. Use Python 3.11–3.13 and uv. The first training run needs internet access for the dataset and pretrained weights. The default local workflow requires no API key.

### Run the news classifier

The repository includes the verified linear ONNX model, its fitted vocabulary and a responsive web interface. FastAPI serves the page, its fonts, the animated globe and the model from the same process. The interface requires no JavaScript build step.

To get the source, clone the repository with `git clone https://github.com/sabishaikh01/NewsBench.git` or extract the project ZIP. Open the `NewsBench` folder and run

```bash
uv run --frozen --only-group serving python -m uvicorn src.inference.api:app --host 127.0.0.1 --port 8000
```

If you have already installed the full training environment on Windows, run these PowerShell commands instead.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m src.cli verify
& $py -m src.cli serve
```

Open [NewsBench](http://127.0.0.1:8000/). The first example runs automatically against the loaded model. Scores estimate the topic of an article and do not verify factual accuracy.

- **Single** accepts an English headline or article up to 4,096 characters. Choose an example or replace the text and select **Classify article**. Ctrl+Enter or ⌘+Enter also runs a prediction.
- **Batch** accepts up to 32 articles, one per line. Paste them or import a UTF-8 `.txt` file of up to 1 MiB. Select a result for its probabilities or export the batch as CSV.
- **History** keeps up to 20 recent runs in the current tab's memory. Reloading clears the list. The theme preference is saved locally.
- **Model online** shows the active model version and lets you recheck server health. The [model report](http://127.0.0.1:8000/report) describes the full benchmark, even if the server is running a smoke model.

The interface respects reduced-motion settings. Hover over the globe or use the Tab key to reach its pause button. Asset credits and licenses are in [LICENSES.txt](src/inference/web/assets/LICENSES.txt).

### Use the API

Open the [interactive API docs](http://127.0.0.1:8000/docs) or try the following commands in a second PowerShell terminal. Stop the server with Ctrl+C.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body '{"text":"The team scored two goals to win the football championship."}'
Invoke-RestMethod -Uri http://127.0.0.1:8000/batch -Method Post -ContentType application/json -Body '{"texts":["Shares rose as earnings increased.","New chips speed up computer graphics."]}'
```

### On a fresh machine

Install uv if needed with `python -m pip install uv`. Run one setup command for your device.

| Purpose | Command |
|---|---|
| CPU training and development | `uv sync --frozen --extra cpu` |
| NVIDIA training with CUDA 12.8 wheels | `uv sync --frozen --extra cu128` |
| Serve the trained model without installing PyTorch | `uv run --frozen --only-group serving python -m uvicorn src.inference.api:app --host 127.0.0.1 --port 8000` |

After the training setup use `.\.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on Linux and macOS. The examples below assume this environment is active. Use `source .venv/bin/activate` in Bash or `.\.venv\Scripts\Activate.ps1` in PowerShell. You can also invoke the Python executable directly.

## Run the workflow

| Step | Command |
|---|---|
| Run offline tests | `python -m pytest` |
| Lint, format check and type check | `python -m ruff check src tests scripts`, `python -m ruff format --check src tests scripts`, `python -m mypy src tests scripts` |
| Check eight fitted models and two mock LLM variants | `python -m src.cli smoke` |
| Compare seeds 42, 43 and 44 on a fixed subset | `python -m src.cli multiseed --smoke` |
| Train all six neural models across three seeds with one TF-IDF reference | `python -m src.cli multiseed --model neural` |
| Prepare the full dataset and check hashes | `python -m src.cli prepare` |
| Reproduce the DVC data stage | `python -m dvc repro prepare` |
| Train all models, evaluate, export, check the API and measure drift | `python -m src.cli pipeline` |
| Train one model | `python -m src.cli train --model lora` |
| Resume training from the latest complete epoch | `python -m src.cli train --model lora --resume` |
| Run the Optuna CNN search | `python -m src.cli tune --set tune.trials=15` |
| Score stored predictions, including cross-validation | `python -m src.cli evaluate` |
| Evaluate prediction sets from saved expanded-run outputs | `python -m src.cli conformal --model all` |
| Visualize fine-tuned BERT attention | `python -m src.cli explain` |
| Export and benchmark trained models | `python -m src.cli export` |
| Check drift against the official test set | `python -m src.cli monitor` |
| Check drift against a local CSV containing a text column | `python -m src.cli monitor --set monitor.current_csv=incoming.csv` |
| Compare Evidently and two embedding tests on the same samples | `python -m src.cli monitor --semantic` |
| Audit training labels using out-of-fold predictions | `python -m src.cli audit` |
| Execute both notebooks into the run folder | `python scripts/notebooks.py full` |
| Regenerate the interactive report | `python scripts/report.py full` |
| Test the current serving bundle in-process | `python -m src.cli verify` |
| Serve the default bundle | `python -m src.cli serve --port 8000` |

With GNU Make, use `make smoke`, `make train MODEL=lora`, `make pipeline DEVICE=cu128`, `make eval`, `make report`, `make check` or `make serve PROFILE=smoke`. Make uses the CPU extra unless you specify `DEVICE=cu128`. Bash wrappers include `bash scripts/train.sh --smoke`, `bash scripts/eval.sh --smoke` and `bash scripts/serve.sh --smoke`.

**Smoke mode** trains on 128 articles, validates on 32 and scores 32. It runs two short Optuna trials, two-fold baseline cross-validation, export, HTTP contract checks, drift analysis and report generation in `runs/smoke`. The smoke profile uses a smaller BERT backbone for `lora` and smaller adapters for `distilbert` and `deberta`. Its scores only check the pipeline. Use `--smoke` with individual commands or `smoke` as the notebook and report argument.

**Fresh checkout or ZIP** — DVC requires a Git repository. Run `git init` inside an unpacked ZIP before the DVC command if it has no repository. The ordinary preparation and pipeline commands work without Git. Training generates checkpoints, raw data, prediction arrays and MLflow logs locally. Published metrics are under `reports/full`. New runs write to `runs/full` by default. Use `--set output=runs/experiment2` to keep the checked-in serving bundle unchanged.

## Architecture

```mermaid
flowchart TD
    A["AG News pinned Parquet"]
    B["Validate schema and hashes"]
    C["Normalize, remove overlaps, stratify"]
    D["DVC data snapshot"]
    E["TF-IDF and logistic regression"]
    F["Text CNN"]
    G["Fine-tuned BERT"]
    H["LoRA BERT"]
    P["LoRA DistilBERT"]
    Q["LoRA DeBERTa-v3-small"]
    R["Frozen MiniLM and logistic regression"]
    S["Zero-shot and few-shot prompts"]
    T["Four-label scoring with parse errors"]
    I["Distilled student"]
    J["Validation calibration and held-out metrics"]
    K["Model card and interactive comparison"]
    L["ONNX export and parity checks"]
    M["Versioned CPU bundles"]
    N["FastAPI single and batch inference"]
    O["Evidently drift reports"]
    subgraph robustness["Robustness"]
        U["HuffPost loader and label mapping"]
        V["Leakage audit for exact and near duplicates"]
        W["HuffPost cohorts and publication periods"]
        X["AG News perturbation slices"]
        Y["Robustness evaluation without retraining"]
    end

    A --> B
    B --> C
    C --> D
    D --> E
    D --> F
    D --> G
    D --> H
    D --> P
    D --> Q
    D --> R
    D --> S
    S --> T
    T --> K
    H -->|training logits| I
    D --> I
    E --> J
    F --> J
    G --> J
    H --> J
    I --> J
    P --> J
    Q --> J
    R --> J
    J --> K
    E --> L
    I --> L
    L --> M
    M --> N
    D --> O
    U --> V
    D -->|Training and validation articles| V
    V -->|Mapped and deduplicated| W
    D -->|Test articles| X
    D -->|Clean test set| Y
    X -->|First sentence, truncation and typos| Y
    W --> Y
    J -->|Calibrated classifiers| Y
    Y -->|Scores, drops and intervals| K
```

## DistilBERT with LoRA

The `distilbert` model freezes [DistilBERT base uncased](https://huggingface.co/distilbert/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be) and trains LoRA adapters plus both classification layers. The existing tokenizer uses the same verified WordPiece vocabulary. The first smoke or full run downloads about 268 MB of DistilBERT weights to `.cache/hf`. Offline pytest uses a tiny local model. No new Python packages are required.

| Config key | Full run | Smoke run | Purpose |
|---|---|---|---|
| `distilbert.id` | `distilbert/distilbert-base-uncased` | Same | Model repository |
| `distilbert.revision` | `12040accade4e8a0f71eabdb258fecc2e7e948be` | Same | Immutable revision checked against the pins in `src/models/assets.py` |
| `distilbert.rank` | 16 | 4 | Adapter rank |
| `distilbert.alpha` | 32 | 8 | LoRA scaling numerator, divided by rank |
| `distilbert.targets` | `[q_lin, v_lin]` | Same | Unique attention projections. Also supports `k_lin` and `out_lin` |
| `train.lr.distilbert` | 0.0002 | Same | AdamW learning rate for the adapters and head |

Run the offline tests, then exercise just this model and its checkpoint recovery.

```bash
python -m pytest tests/test_distilbert.py
python -m src.cli train --smoke --model distilbert
python -m src.cli train --smoke --model distilbert --resume
```

For a full training run with an independent output folder, use the following commands. The smaller microbatch keeps an effective batch of 128 on one GPU.

```bash
python -m src.cli train --model distilbert --set output=runs/distilbert --set train.batch_size=16 --set train.accumulation=8
python -m src.cli evaluate --set output=runs/distilbert
```

Validation macro-F1 selects the best checkpoint. The test split is reserved for reporting. Inspect `models/distilbert/run.json` under the run folder for the seed, source revision, SHA-256 hashes, adapter settings and MLflow run ID. To check the entire comparison pipeline, run `python -m src.cli smoke` and open `runs/smoke/report.html`. The existing student teacher and the ONNX export choices are unchanged.

## DeBERTa-v3-small with LoRA

The `deberta` model uses [Microsoft's pinned DeBERTa-v3-small](https://huggingface.co/microsoft/deberta-v3-small/tree/a36c739020e01763fe789b4b85e2df55d6180012). Transformers loads this checkpoint with its DeBERTa-v2 implementation, eager relative attention and a case-sensitive SentencePiece tokenizer. Only the LoRA adapters, pooler and four-class head train. Validation macro-F1 selects the checkpoint before test scoring.

Run `uv sync --frozen --extra cu128` for CUDA or `uv sync --frozen --extra cpu` for CPU. The lockfile selects 0.2.1 for the new dependency `sentencepiece>=0.2.1,<0.3`. The first training or smoke run downloads about 289 MB to `.cache/hf`. The loader verifies SHA-256 hashes for the weights, model configuration, tokenizer configuration and SentencePiece vocabulary. The hashes, seed, revision and adapter settings are recorded in MLflow and `models/deberta/run.json`.

| Config key | Full run | Smoke | Purpose |
|---|---|---|---|
| `deberta.id` | `microsoft/deberta-v3-small` | Same | Model repository |
| `deberta.revision` | `a36c739020e01763fe789b4b85e2df55d6180012` | Same | Immutable revision checked against `src/models/assets.py` |
| `deberta.rank` | 16 | 4 | Adapter rank |
| `deberta.alpha` | 32 | 8 | LoRA scaling numerator, divided by rank |
| `deberta.targets` | `[query_proj, value_proj]` | Same | Unique attention projections. Also supports `key_proj` |
| `train.lr.deberta` | 0.0002 | Same | AdamW learning rate for adapters, pooler and classifier |

Run the offline tests with a tiny local tokenizer and model, then check training and checkpoint recovery with the real backbone.

```bash
python -m pytest tests/test_deberta.py
python -m src.cli train --smoke --model deberta
python -m src.cli train --smoke --model deberta --resume
```

For a full run with separate output, use the prepared AG News split.

```bash
python -m src.cli train --model deberta --set output=runs/deberta
python -m src.cli evaluate --set output=runs/deberta
```

On one GPU the shared trainer halves the microbatch after a CUDA out-of-memory error and increases accumulation to preserve the effective batch size. It retries from the last completed epoch when available. To start with a smaller microbatch, append `--set train.batch_size=16 --set train.accumulation=8` to the full training command. If even a single example cannot fit, the trainer surfaces the error.

## Sentence embeddings and logistic regression

`embed_lr` converts each article into a 384-dimensional vector using the frozen
[all-MiniLM-L6-v2 encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41).
It averages the last hidden states of the non-padding tokens and L2-normalizes the result.
The same logistic regression solver as the TF-IDF baseline fits only the training rows.
Use validation macro-F1 to compare settings. Temperature scaling uses validation predictions
and the test split is reserved for reporting.

| Config key | Full run | Smoke | Purpose |
|---|---|---|---|
| `embed_lr.id` | `sentence-transformers/all-MiniLM-L6-v2` | Same | Frozen encoder repository |
| `embed_lr.revision` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Same | Revision pinned in `src/models/assets.py` |
| `embed_lr.c` | 4.0 | Same | Inverse regularization strength. Must be finite and positive |
| `embed_lr.batch_size` | 64 | 16 | Articles per encoder pass. Reduce to save memory |
| `embed_lr.max_length` | 96 | 48 | Maximum WordPiece length including special tokens, from 8 to 256 |

The first run downloads about 91 MB to `.cache/hf` and verifies SHA-256 hashes of
the weights, encoder configuration and uncased WordPiece vocabulary. The existing
Transformers, PyTorch and scikit-learn packages are sufficient. The offline tests
use a tiny local encoder.

```bash
python -m pytest tests/test_embed_lr.py
python -m src.cli train --smoke --model embed_lr
python -m src.cli evaluate --smoke
```

For a full run in a separate output folder, use the prepared AG News data.

```bash
python -m src.cli train --model embed_lr --set output=runs/embed_lr --set embed_lr.batch_size=64
python -m src.cli evaluate --set output=runs/embed_lr
```

Training time includes computing the training embeddings on CUDA when available (CPU
otherwise) and fitting the linear head. The CPU latency measurement includes tokenization,
encoding, pooling and classification for a single article. Total parameters include the
frozen encoder. The four-class head has 1,540 trainable coefficients and intercepts.

The run stores the complete CPU pipeline in `models/embed_lr/pipeline.joblib` and records
the seed, revision, hashes and settings in `models/embed_lr/run.json` and MLflow. Only load
trusted joblib files. Like the TF-IDF baseline, this model refits on each training
command and has no neural checkpoint to resume. The ONNX serving choices stay
restricted to the TF-IDF baseline and student. Run `python -m src.cli smoke` to include
`embed_lr` in the comparison, report and model card.

## Zero-shot and few-shot LLM baseline

`--model llm` runs inference twice over the same validation and test rows. It fits no
weights. `llm_zero` includes no demonstrations. `llm_few` uses a single balanced sample
drawn without replacement from **training only** with the configured seed. The exact
training row positions are saved in the run manifest. Neither prompt contains a
held-out answer. Use validation macro-F1 to compare the two strategies.

The default local backend uses [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)
through Transformers. The first real run downloads about 1 GB into `.cache/hf`.
NewsBench resumes interrupted Qwen weight downloads when the host supports byte
ranges. It checks SHA-256 hashes for the complete weights, tokenizer, chat template
and configuration files before loading. Greedy generation processes one article at a time, using
BF16 on supported CUDA devices, FP16 on other CUDA devices or FP32 on CPU.
Prompts plus completions are limited to 4,096 tokens to control memory use.
No additional packages are required.

| Config key | Default | Meaning |
|---|---|---|
| `llm.backend` | `local` | `api` requires explicit opt-in. Smoke requires `mock` |
| `llm.id` | `Qwen/Qwen2.5-0.5B-Instruct` | Pinned local model |
| `llm.revision` | `7ae557604adf67be50417f59c2c2f167def9a775` | Immutable local revision |
| `llm.shots_per_class` | 1 | Training examples per topic for few-shot prompts, from 1 to 3 |
| `llm.article_chars` | 512 | Character limit for each article, from 64 to 1,024 |
| `llm.max_new_tokens` | 8 | Completion budget, from 4 to 32 tokens |
| `llm.api.model` | Empty | Exact versioned model name sent to the provider |
| `llm.api.revision` | Empty | Provider revision recorded in the cache identity and manifest |
| `llm.api.input_usd_per_million` | Unset | Explicit USD rate per million input tokens |
| `llm.api.output_usd_per_million` | Unset | Explicit USD rate per million completion tokens |

### Offline checks

The LLM smoke backend generates deterministic fixture responses, including ambiguous
answers, without touching the network, downloading Qwen or reading credentials.
The offline tests also decode with a tiny randomly initialized local Qwen model.
The wider smoke pipeline needs the existing AG News snapshot and earlier model
assets cached for a completely offline run.

```bash
python -m pytest tests/test_llm.py tests/test_llm_api.py
python -m src.cli train --model llm --smoke
python -m src.cli evaluate --smoke
python -m src.cli smoke
```

### Real local evaluation

The full run generates two answers per validation and test article and can take
considerably longer than a fitted classifier. Keep the results in a separate folder.

```bash
python -m src.cli train --model llm --set output=runs/llm
python -m src.cli evaluate --set output=runs/llm
```

Only an entire label matches after trimming whitespace and ignoring case.
The accepted labels are `World`, `Sports`, `Business` and `Sci/Tech`. Ambiguous,
empty or explanatory replies count as errors. They stay in the accuracy denominator,
count as false negatives for their true topics and appear in an `Unparseable`
confusion column. Macro-F1 averages only the four real classes. The prediction
archives store integer IDs 0–3 and use 4 to mark a parse failure.

Inspect `results.csv`, `MODEL_CARD.md` and each variant's `run.json` and `stats.json`
for parse failures, tokens, cost, cache hits and provenance. The smoke and pipeline
commands also generate `report.html`. Hard labels have no probability calibration
metrics. CPU latency measures prompt construction, tokenization, the chat template,
local generation, decoding and label parsing on the first test article.
API and mock CPU timings are left blank. Usage totals cover the validation and test
calls and exclude the separate CPU timing loop. Existing ONNX serving options stay unchanged.

### Optional API adapter

The adapter is **off by default**. To opt in, set `NEWSBENCH_LLM_URL` to the full HTTPS
Chat Completions endpoint and supply `NEWSBENCH_LLM_API_KEY` through the process
environment. Keep credentials out of config files, source control and command arguments.
Supply all four `llm.api.*` settings in addition to `--set llm.backend=api`. The provider
must accept greedy chat completions with a seed and report prompt and completion token counts.
Enabling it sends article excerpts and, in few-shot mode, labeled training examples to the
provider. Each uncached request may incur charges.

The cache under `.cache/llm_api` stores responses and usage under hashes of the
endpoint, revision and request content. Changing the model, prompt, seed or decoding
budget produces a different key. Cache hits add zero new tokens and cost. The estimate
is the sum of the input and output token counts times their respective rates, divided
by one million. Set both rates explicitly, even for a free endpoint. HTTP failures
and missing usage stop the run without automatic retries. Cached responses stay local.

## HuffPost evaluation data

This loader prepares an external evaluation view in memory. It never fits a
model, changes the AG News splits or uses external labels for model selection.
No login or API key is required. Run from the project root.

```bash
python -m src.data.external --set output=runs/phase2-step1
python -m src.data.external --offline --set output=runs/phase2-step1
python -m pytest tests/test_external.py
```

The first command downloads the [pinned JSON Lines file](https://huggingface.co/datasets/heegyu/news-category-dataset/resolve/304a05a55bc6abc0446d8fae0d0771716b6a271a/data.json)
if no verified copy is available. The second requires a valid cached copy and
uses local MLflow. The fixture tests run without the download. Both commands
record counts in `huffpost_manifest.json` under the output folder, which
defaults to `runs/huffpost`. The manifest includes the MLflow run ID, source
revision, exact mapping, raw and mapping SHA-256 digests, normalization hash
and a hash of the ordered text and label columns. MLflow receives counts and
the manifest. Article text stays local.

| Setting in `configs/default.yaml` | Default | Purpose |
|---|---|---|
| `robustness.external_root` | `runs/external` | Verified raw data under `huffpost/<revision>/data.json` |
| `robustness.label_mapping` | `configs/labels/huffpost.yaml` | Exact, case-sensitive category mapping. Relative paths start at the repo root. |

The loader checks SHA-256 `2cfc51fa4a82a96ecbe251fa383737aa1dea2e0a517f61dece633fcc25a4a065`
on every read and publishes a download only after verification. The source is
Rishabh Misra’s [News Category Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset),
from HuffPost, via the [Hugging Face mirror](https://huggingface.co/datasets/heegyu/news-category-dataset)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

For each mapped row, join the headline and short description with one space
and apply the same `clean_text` normalization as AG News. Keep either field
alone when the other is empty. The resulting frame contains `text`, the
integer `label` in AG News order, and the source `date` as metadata. Only
`text` is model input. Source order is preserved.

| Target | Source categories | Usable | Empty text dropped |
|---|---|---:|---:|
| World | WORLD NEWS | 3,299 | 0 |
| Sports | SPORTS | 5,077 | 0 |
| Business | BUSINESS | 5,991 | 1 |
| Sci/Tech | SCIENCE (2,206), TECH (2,104) | 4,310 | 0 |

The pinned file has 209,527 rows. The default mapping keeps 18,677 and
drops 190,850. Of those drops, 190,849 are from 37 categories with no
assigned target, including POLITICS, ENTERTAINMENT, WORLDPOST and THE WORLDPOST.
One BUSINESS record has empty text. See `unmapped_by_category` for every
excluded category. The mapped subset covers only these five editorial
categories and cannot represent the full HuffPost distribution.

### Check HuffPost overlap with AG News

After caching HuffPost, run the audit from the project root with the existing
AG News snapshot. The command verifies the saved training and validation
Parquet digests and never opens test articles, prepares data or loads a model.
The audit always uses local inputs. `--offline` also forces local MLflow.

```bash
python -m src.evaluation.leakage --offline --set output=runs/phase2-step2
python -m pytest tests/test_leakage.py
```

Both loaders apply the same HTML decoding, Unicode NFKC and whitespace
cleanup once. Exact matches compare the resulting text after case-folding.
For near matches, the audit splits that text into Unicode words (`\w+`) and
computes the Jaccard similarity of distinct consecutive three-word sequences.
The score is the size of the intersection divided by the size of the union.
An inverted index counts intersections for every pair that shares a trigram.
Shorter texts receive only the exact check. Comparisons include different
class labels because two publishers can categorize the same story differently.

| Setting in `configs/default.yaml` | Inclusive cutoff | Reason |
|---|---:|---|
| `robustness.leakage.primary` | 0.80 | Require most wording to be shared for default exclusion. |
| `robustness.leakage.sensitivity` | 0.60 | Check whether allowing more editing changes the counts. |

Use `--set robustness.leakage.primary=0.85` to override a cutoff. The lower
cutoff must be positive and below the primary cutoff, which cannot exceed 1.
These are screening rules. Paraphrases and short excerpts can escape them.

The run folder defaults to `runs/leakage` and contains three audit files.

- `leakage.csv` gives exact, near-only and total unique HuffPost counts by
  mapped class and threshold for `train`, `val` and their `union`. Each ID
  counts once per group, with exact matches taking priority. `share_mapped`
  uses all mapped HuffPost rows as its denominator. `share_class` uses only
  that class. Both are fractions between 0 and 1.
- `flagged_huffpost_ids.csv` contains one best hit per qualifying ID and split,
  including the match type, Jaccard score (1 for exact), zero-based AG News
  row, labels and exclusion flags. Ties favor the earliest reference row.
  A header-only file means no matches at either cutoff.
- `leakage.json` records the thresholds, split and source hashes, output hashes,
  peak non-exact scores, counts and MLflow run ID. MLflow receives the three
  files and metrics without any article text.

Each `load_huffpost` result exposes `ids` aligned with its unmodified `frame`.
An ID combines `huffpost:`, the raw file SHA-256 and the original one-based
JSONL line number. To form a separate evaluation subset, verify the manifest's
source, mapping and view hashes, then exclude the union of IDs with
`primary=True` across both splits. Use `sensitivity=True` for the looser rule.
Keep the full frame for the original comparison. No source rows are deleted.

For the pinned snapshot and default mapping, none of 18,677 mapped articles
matched 107,828 training or 11,981 validation rows at either cutoff. The
highest non-exact scores were 0.1905 and 0.1250, respectively. This check
measures shared wording and cannot rule out coverage of the same event.

### Robustness slices and publication periods

Run the input check from the repository root after preparing the full AG News
snapshot, caching the pinned HuffPost file and running the leakage audit.
The pinned BERT, DeBERTa, MiniLM and Qwen tokenizer files must already be in
`.cache/hf`. The preview checks their hashes and works offline without model
weights. It reads the verified test parquet and generates the views in memory.
It does no training, tuning or scoring.

```powershell
python -m scripts.preview_slices --set output=runs/phase2-step3
python -m pytest tests/test_robustness_slices.py tests/test_truncation.py tests/test_periods.py
```

Open `slice_examples.html` in the output directory (default `runs/slices`).
Each panel shows three examples. The preview favors changed articles so even
rare cuts are visible. Use the changed counts in `slices_manifest.json` to
judge how often a slice actually alters the input. The manifest includes the
seed, source hashes, ordered slice hashes, edit counts and local MLflow run ID.
MLflow records the manifest, metrics, `period_counts.csv` and `period_ids.csv`.
Keep the HTML and `slice_examples.json` local because they contain article text.

The following keys live under `robustness.slices` in `configs/default.yaml`.
For example, add `--set robustness.slices.seed=43 --set output=runs/slices-43`
to compare a second draw in its own directory.

- `seed` defaults to 42 and is independent of the data split. It controls
  typo edits, example ordering and period sampling. The first sentence and
  token boundaries are fixed for a given article and tokenizer.
- `typo_rates` defaults to `[0.01, 0.03, 0.05]`. Each article gets an RNG
  initialized from SHA-256 of the seed and text. Stochastic rounding sets a
  budget of Unicode letter positions. A swap uses two adjacent letters,
  a deletion or substitution uses one, and no position is reused. Very short
  inputs can stay unchanged. Punctuation, spaces and digits are preserved.
- `token_limits` defaults to `[16, 32, 64]`. See the table below for units.
- `cutoff` defaults to `"2018-01-01"`. Earlier dates are strictly before
  the cutoff. The later period includes the cutoff. The mapped World category
  first appears in 2017, so an earlier cutoff can leave a class empty.
- `leakage_dir` defaults to `runs/phase2-step2`. The loader verifies the
  audit against the current sources and checks the flagged IDs file hash.
  The de-duplicated cohort excludes the union of primary flags for training
  and validation before balancing.

The first-sentence view approximates a headline because the stored AG News
text has no separate title boundary. It retains sentence punctuation and
handles common titles, decimals and abbreviations heuristically. On the
pinned test set, 1,958 of 7,600 articles have a shorter first-sentence view.

| Model | What a budget of K tokens retains |
| --- | --- |
| TF-IDF baseline | First K normalized word tokens of at least two word characters, before bigram construction. No encoder length cap. |
| CNN, student, BERT, LoRA, DistilBERT | BERT WordPiece, including special tokens, capped at `train.max_length`. The CNN uses the same tokenizer as BERT. |
| DeBERTa | Its own SentencePiece tokenizer with the same encoder cap. |
| Embedding LR | MiniLM WordPiece capped at `embed_lr.max_length`. |
| Qwen zero-shot and few-shot | First apply `llm.article_chars`, then retain up to K article tokens ending at a complete character. Prompt instructions and demonstrations keep their original budgets. |

Encoders use the training encoder's padding and truncation. The input IDs and
attention masks define the slice. Decoded previews can change case or spacing
and should never be tokenized again for scoring. A 64-token cut may have very
little effect on short articles.

For each HuffPost cohort and period, rank stable article IDs by SHA-256 of
the seed and ID, then take the rarest class count per class without replacement.
The pinned audit excludes zero IDs, so the two selections coincide. Both
contain 1,612 articles per class earlier and 141 per class later. The time
panels compare separate articles in the same class. Later-period estimates
will have more sampling uncertainty, and editorial changes can also affect
the comparison. No publication date is inferred for AG News.

**How many articles changed?**

Keeping only the first sentence changed **1,958 of 7,600** AG News test
articles. Typos affected **7,583** articles at 1% and **7,600** at both
3% and 5%. The rates apply to eligible letters within each article.

The table shows how many of the 7,600 articles each token budget shortened.
The saved `runs/phase2-step3/slices_manifest.json` includes tokenizer checks
even for models without full-run scores. A changed input can still produce
the same prediction.

| Tokenizer and models | 16 tokens | 32 tokens | 64 tokens |
|---|---:|---:|---:|
| Words (TF-IDF) | 7,550 | 5,233 | 119 |
| BERT WordPiece (CNN, BERT, LoRA BERT, student, DistilBERT) | 7,600 | 7,112 | 1,058 |
| MiniLM WordPiece (embedding baseline) | 7,600 | 7,112 | 1,058 |
| SentencePiece (DeBERTa) | 7,600 | 7,010 | 802 |
| Qwen (zero-shot and few-shot, including the article character limit) | 7,600 | 6,996 | 1,024 |

### Score existing classifiers on shifted data

`python -m src.cli robustness` runs inference only. It dispatches before
data preparation and never calls training, tuning, cross-validation or
temperature fitting. The default output is `runs/full` or `runs/smoke`
with `--smoke`. Each invocation replaces the three robustness data files and
refreshes the report and model card. Use a separate output directory to
preserve an earlier comparison.

```powershell
# Offline CPU checks using existing smoke bundles
python -m src.cli robustness --smoke
python -m src.cli robustness --smoke --model baseline --set robustness.model_root=runs/smoke --set output=runs/baseline-check

# Full-profile evaluation, only when ready
python -m src.cli robustness --model baseline
python -m src.cli robustness --model distilbert --set robustness.multiseed_root=runs/multiseed
python -m src.cli robustness --model deberta --set device=cuda --set robustness.batch_size=4
python -m src.cli robustness
```

Use `--model all` (default), `neural`, a classifier ID, `llm`, `llm_zero`
or `llm_few`. Only load trusted local training runs. For each classifier
the loader verifies the SHA-256 of `models/<id>/pipeline.joblib` or
`best.safetensors` against `stats.json`, restores the saved `config.json`,
and applies the positive `calibration.json` temperature marked `fitted_on=val`.
Transformers need their original pinned assets cached locally. Use the
training artifacts for comparison because an exported ONNX graph can have
different scores and its own calibration.

| Setting | Default | Effect |
| --- | --- | --- |
| `robustness.device` | `cpu` | `--set device=cuda` is a shortcut for this command. TF-IDF stays on CPU. |
| `robustness.batch_size` | 16 | Bound the number of articles in one inference batch. |
| `robustness.neural_clean_tolerance` | 0.0005 | Maximum absolute difference in clean macro-F1 for neural models. Use a value in [0, 1) or zero for an exact match. |
| `robustness.model_root` | `null` | Read models and `results.csv` from `output`. Set the source separately when writing elsewhere. |
| `robustness.multiseed_root` | `null` | Search `seed-<n>/models` in the source itself, or `runs/multiseed` / `runs/multiseed-smoke` for the default source. Override for a custom suite. |
| `multiseed.seeds` | 42, 43, 44 | Look for these training seeds. Prefer the suite for duplicate seeds. |
| `multiseed.bootstrap_seed` | 1729 | Seed for reproducible 95% percentile intervals. |
| `eval.bootstrap` | 2,000 full / 100 smoke | Number of bootstrap draws. |

Incomplete bundles appear as **not run** with a reason when no eligible
seed remains. The manifest lists skipped seeds even if another seed succeeds.
Older multi-seed runs can lack per-seed calibration. Their saved logits
alone are insufficient. Prompt-only LLM runs have no calibrated classifier
bundle, so no prompt is sent and no cached answer is reused.

The scorer checks the dataset and ordered test view, then compares each
reproduced clean macro-F1 with its `results.csv` or suite `per_seed.csv`
reference. The scikit-learn classifiers `baseline` and `embed_lr` always use
a strict absolute tolerance of 0.000005. Neural models use 0.0005 by default
because CPU FP32 and GPU BF16 can give different predictions on close
decisions. Use `--set robustness.neural_clean_tolerance=0.0001` to tighten
the neural check. A difference above the applicable tolerance stops the run
before publication. Smoke runs use their own references.

Any accepted nonzero neural difference logs a warning. Each entry in
`robustness.json` under `manifest.bundles` and in `robustness_manifest.json`
under `bundles` records `stored_macro_f1`, `reproduced_macro_f1`,
`clean_macro_f1_diff` (reproduced minus stored) and `clean_tolerance`.
Stored scores serve only as verification references.

Full evaluation requires the pinned local HuffPost snapshot and the verified
Step 2 audit. For smoke, the command scores up to 32 existing AG News test
examples and up to four articles per HuffPost class and period per cohort.
When the external cache or audit is absent, smoke alone can use explicitly
marked `smoke_fixture` inputs. Invalid checksums still fail. With no trained
models the command reports availability only. Run the offline tests with
`python -m pytest tests/test_robustness.py tests/test_robustness_metrics.py tests/test_robustness_models.py`.

**Reading the results**

- `robustness.csv` and the `results` array in `robustness.json` contain the
  clean score, seven AG News perturbations and six HuffPost views per
  eligible model at the default settings. Each row includes sample size,
  macro-F1, accuracy and the drop. Each drop subtracts slice macro-F1 from
  the clean macro-F1 reproduced in this run for that model and seed. Positive drops indicate
  worse performance. Stronger corruption often hurts, but small samples
  can fluctuate. A confidence interval crossing zero is inconclusive.
- AG News intervals resample the same article indices for clean and shifted
  predictions. The two publishers have no article pairing, so HuffPost drops
  use independent bootstrap samples of each corpus. For multiple training
  seeds the same resampled articles are shared across seeds, then drops are
  averaged within each draw. Sample standard deviations across seeds are
  reported separately. A single run has a blank standard deviation.
- HuffPost rows include F1 for each class, confusion counts (true rows,
  predicted columns in label order) and a second macro-F1 on a deterministic
  class-balanced subset. Multi-seed matrices show mean counts. Exact counts
  and scores for each seed are in `per_seed`. Structured CSV cells use JSON.
- `robustness_manifest.json` records input and output checksums, model
  versions, effective token budgets, calibration hashes, slice and bootstrap
  settings, and the local MLflow run ID. MLflow receives the metrics, data
  files, report and model card. The robustness tables contain no article text.

### Read or rebuild the robustness report

After scoring, open `report.html#robustness` in the run folder. The heatmap
shows each model's macro-F1 above its signed drop. The expandable tables show
the exact values and 95% bootstrap intervals without JavaScript. The HuffPost
tables include per-class F1, balanced macro-F1 and the number scored in each
view. The Step 2 overlap counts cover the entire mapped pool, even when a
smoke run scores a small sample. `MODEL_CARD.md` contains a compact summary.

To refresh either a complete benchmark or a standalone Step 4 folder from
saved results, run the matching profile command from the repository root.
These commands do no scoring or fitting.

```powershell
python -m scripts.report smoke
python -m scripts.report smoke --run-dir runs/phase2-step4-smoke --leakage-dir runs/phase2-step2
python -m scripts.report full
python -m pytest tests/test_robustness_report.py
```

`python -m scripts.report full` updates both `runs/full/report.html` and
`runs/full/MODEL_CARD.md`. It reads the newest `robustness-YYYYMMDD-HHMMSS`
folder under `runs/full` with a saved `robustness.json` and a full-profile
manifest. The timestamp in the folder name determines the order. Newer
smoke runs are skipped. If there is no matching run, both outputs show
“not run” in place of the robustness tables. The source folder stays unchanged.

Use `--run-dir` pointing to an individual run to rebuild its own report
from its local `robustness.json`. The renderer checks all row profiles against
the manifest and target profile, and verifies the result hash and declared
profile when a sidecar manifest exists.
New results include the verified aggregate Step 2 counts. For older files,
`--leakage-dir` selects the audit directory (default `runs/phase2-step2`).
Only a matching SHA-256 is accepted. An absent default audit leaves its
counts unavailable. Missing measurements and synthetic external fixtures
never supply scores.

Headline-only approximates a title with the first sentence. The HuffPost
mapping drops most categories and supplies the only external source and
the only publication-period comparison. These choices limit the scope of
the measurements. Smoke scores are for checking the pipeline.

## Split conformal prediction

The offline `conformal` command reads the expanded run named in
`runs/last_expanded_path.txt`. Smoke mode uses `runs/last_expanded_smoke_path.txt`
and requires an existing expanded smoke run. The CLI never prepares a split,
loads weights, runs inference or refits temperatures. It checks the saved
classifier identities, completion checksums, ordered validation and test views,
and validation calibration files. Missing inputs stop the command.

```bash
python -m src.cli conformal --smoke
python -m src.cli conformal --model all
python -m src.cli conformal --model distilbert --set conformal.alpha=0.05
python -m src.cli conformal --model baseline --set conformal.max_set_size=2 --set conformal.split_validation=false
python -m pytest tests/test_conformal.py tests/test_conformal_run.py tests/test_conformal_cache.py tests/test_conformal_repeat.py
```

Select any of the eight fitted model IDs, `neural` for the six repeated
models, or `all` (default). The settings live under `robustness.conformal`
in `configs/default.yaml` to preserve training resume hashes. The CLI accepts
`--set conformal.<key>=<value>` as shorthand.

| Key | Default | Meaning |
|---|---:|---|
| `alpha` | 0.1 | Target marginal coverage is 1 − alpha. Alpha must be strictly between 0 and 1. |
| `max_set_size` | 1 | Flag empty sets and sets larger than this limit (1–4) for review. |
| `split_validation` | true | Also fit on one stratified half of validation and check on the other half and on test. |
| `split_seed` | 1729 | First validation split seed. Every model uses the same splits. |
| `repeats` | 20 | Number of splits using consecutive seeds from `split_seed` (1729 through 1748 by default). |
| `use_cache` | true | Include verified shifted views from the latest completed probability cache in the selected full run. |

### Caching shifted probabilities

The probability cache is **gitignored** under the expanded run folder.
To regenerate it on the full-run CUDA machine, run `scripts/cache_conformal.py`
as a module from the repository root, then evaluate the saved probabilities.

```bash
python -m scripts.cache_conformal
python -m src.cli conformal --model all
```

Only the first command runs inference. The second can reuse the cache on CPU.
Smoke mode skips the full-profile cache.

The replay checks the Step 3 input hashes in
`runs/phase2-step3/slices_manifest.json` for first sentences, seeded 5% typos
and 16-token truncation. The encoder hashes cover token IDs and masks.
It verifies the mapped HuffPost text, labels and ordered IDs against the
latest full robustness run. All 20 original clean-test macro-F1 scores must
reproduce within an absolute 0.000001 before shifted inference starts.
TF-IDF uses CPU. The other fitted models use CUDA with the original batch
size, precision and saved validation temperatures.

Only `huffpost_full`, `headline`, `truncate_16` and `typos_0.05` are cached.
Each archive in `conformal-cache-<timestamp>/` contains only `probabilities`,
`labels` and `ids`. AG News IDs are zero-based positions in the verified test
order. HuffPost retains its source IDs. The completion manifest records each
file’s SHA-256 after the slice scores reproduce. The conformal manifest
includes these hashes and the clean checks. No article text is exported.
Missing caches leave the four views explicitly skipped. A mismatched cache
stops evaluation.

### Reading the prediction sets

For each model and seed, the command reconstructs calibrated probabilities
as `softmax(logits / temperature)` from `predictions.npz` and `calibration.json`.
LAC scores a candidate class as one minus its probability. Deterministic APS
sorts classes by decreasing probability, breaks ties by class index and sums
the probabilities through the candidate, including its own. Randomization is off.

With *n* validation examples, the threshold is the *k*th smallest true-label
score, where `k = ceil((n + 1) * (1 - alpha))`. This uses the empirical
quantile at `k / n` without interpolation. If `k = n + 1`, the threshold
is 1 and all classes qualify. A set includes every class at or below the
threshold. `predict_sets` returns the membership mask in World, Sports,
Business, Sci/Tech order and a Boolean `needs_review` flag for each row.
There is no forced top label. Even a confident prediction can yield an empty
set under inclusive APS if the largest probability exceeds the threshold.

### Coverage and review rates

Each cell shows **coverage % / review %**. Coverage counts sets containing
the true class. Review counts empty sets and sets with more than one class
(`max_set_size=1`). The target was 90% coverage (`alpha=0.1`).

**Coverage is measured here.** The usual marginal coverage guarantee requires
a scoring rule fixed independently of calibration and exchangeable calibration
and future scores. This run reused validation for temperature scaling and
model selection, so the guarantee does not apply. There is also no separate
guarantee for each class or for a new source such as HuffPost.

The tables use `calibration=full` from `conformal.csv` and `conformal.json`
in `runs/expanded-20261219-204419/conformal-20261220-163231-855990/`.
The six neural models show means over seeds 42, 43 and 44. TF-IDF and
`embed_lr` each ran once. Clean and the three perturbations use the same
7,600 AG News test articles. HuffPost uses all 18,677 mapped articles.

#### LAC

| Model | Clean | HuffPost | First sentence | 16 tokens | 5% typos |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 89.57 / 4.75 | 59.87 / 24.84 | 87.05 / 6.93 | 83.62 / 9.22 | 87.42 / 6.05 |
| Text CNN | 89.58 / 3.16 | 60.98 / 17.09 | 87.43 / 4.31 | 79.41 / 7.82 | 83.36 / 8.00 |
| BERT | 89.98 / 3.05 | 69.92 / 9.51 | 88.01 / 3.71 | 81.15 / 6.07 | 87.12 / 4.63 |
| LoRA BERT | 89.94 / 4.14 | 69.17 / 12.67 | 87.26 / 5.23 | 77.45 / 9.69 | 87.63 / 5.02 |
| Student | 89.49 / 2.07 | 64.02 / 8.69 | 88.00 / 2.37 | 82.37 / 3.33 | 85.25 / 4.64 |
| DistilBERT | 89.97 / 5.99 | 69.14 / 19.64 | 87.79 / 7.12 | 80.08 / 11.19 | 87.94 / 7.00 |
| DeBERTa | 90.25 / 5.16 | 66.61 / 18.06 | 87.38 / 6.92 | 78.84 / 11.29 | 88.26 / 5.96 |
| `embed_lr` | 89.64 / 2.51 | 78.80 / 4.74 | 88.37 / 2.46 | 83.37 / 3.26 | 88.13 / 2.66 |

With LAC, only empty sets triggered review for six models across all five
views. The student and `embed_lr` also produced multi-class sets on
0.44%–0.73% and 1.21%–2.16% of articles, respectively.

#### Deterministic APS

| Model | Clean | HuffPost | First sentence | 16 tokens | 5% typos |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 89.66 / 85.16 | 95.94 / 98.29 | 90.64 / 86.87 | 95.00 / 93.26 | 92.76 / 89.22 |
| Text CNN | 89.77 / 84.08 | 92.99 / 97.29 | 89.55 / 84.65 | 92.21 / 90.14 | 97.63 / 95.30 |
| BERT | 89.50 / 33.96 | 88.34 / 59.77 | 89.29 / 36.21 | 90.43 / 49.51 | 91.73 / 38.07 |
| LoRA BERT | 89.39 / 70.14 | 94.07 / 90.30 | 90.19 / 72.37 | 95.00 / 88.88 | 90.95 / 73.04 |
| Student | 89.73 / 80.32 | 92.47 / 95.04 | 89.12 / 80.28 | 87.32 / 79.67 | 98.01 / 94.98 |
| DistilBERT | 89.78 / 70.86 | 96.40 / 91.73 | 90.36 / 71.72 | 94.08 / 81.42 | 88.67 / 75.00 |
| DeBERTa | 89.71 / 63.96 | 96.36 / 90.29 | 90.38 / 66.46 | 94.96 / 84.42 | 88.06 / 68.26 |
| `embed_lr` | 90.41 / 74.75 | 91.34 / 85.31 | 91.45 / 76.16 | 91.43 / 80.34 | 88.53 / 76.87 |

Deterministic APS produced larger sets. On HuffPost, DistilBERT averaged
2.43 labels per article. Its coverage reached 96.40%, while 91.73% of
articles needed review. Multi-class sets accounted for 90.51% of all
articles and empty sets for 1.22%.

### 20-split validation check

Each stratified split used 5,990 validation articles to set the threshold
and 5,991 to check it. The held-out half was excluded only from threshold
fitting. Across the 16 model and method combinations, mean held-out
coverage was close to 90% (89.81%–90.24%). Mean clean-test coverage ranged
from 89.35% to 90.46%. Rounded to one decimal place, 15 of the 16 test
means fell between 89.5% and 90.5%. LoRA BERT with APS was the exception
at 89.35%.

### Outputs

Each command creates a fresh `conformal-<timestamp>/` folder under its expanded
run. Use `--set output=<new-folder>` to choose another empty location.
The command writes `conformal.csv`, `conformal.json`, `conformal_manifest.json`
and a local MLflow database. The manifest records input and output checksums,
temperatures, model versions, training seeds and validation subset fingerprints.

- In `conformal.csv`, `calibration=full` uses all validation rows. Each
  threshold applies unchanged to the clean test and every available shifted
  view. The `half` rows use the first stratified split, including a
  `val_check` row for the held-out half. For odd counts it gets the extra row.
- Coverage is the fraction of sets containing the true class. The CSV also
  reports mean set size, empty, singleton and multi-class shares, review
  rate (`empty_rate + multi_rate` at the default limit), top-1 accuracy on
  unflagged articles and coverage within each true class. Undefined values
  are blank in CSV and null in JSON.
- The six neural models use separate thresholds for seeds 42, 43 and 44.
  CSV columns give means and sample standard deviations. The JSON `per_seed`
  entries contain each threshold and its measurements. TF-IDF and `embed_lr`
  each ran once and have no seed standard deviation.
- `conformal_splits.csv` summarizes all 20 stratified validation splits.
  For each method, `val_check_mean` and `test_mean` average coverage over
  training seeds within a split, then over splits. The `*_split_std` columns
  measure the sample SD of those split averages. The `*_seed_std` columns
  measure variation across training seeds after averaging each seed over
  splits. The JSON `split_study` includes every split and seed. Since the
  splits overlap and reuse the same test articles, these spreads measure
  sensitivity to the partition and are not confidence intervals.

## Out-of-distribution scoring

An OOD flag means that an article received an unusually high score compared
with AG News validation articles. An unfamiliar article can still receive a
confident prediction, and a familiar one can be hard to classify.

| Score | Models | Higher values mean |
|---|---|---|
| MSP, expressed as `1 - max(p)` | All eight fitted models | Less confidence in the top class |
| Energy, `-T * logsumexp(logits / T)` | Six neural models | Less total evidence on the model's logit scale |

Here `T` is the saved validation temperature and `p = softmax(logits / T)`.
Energy requires raw logits because a common offset changes energy while leaving
the probabilities unchanged. Compare scores within a model and seed.

### Reproduce the OOD evaluation

The scoring command reads the expanded run selected by
`runs/last_expanded_path.txt`. It uses saved arrays only. The separate CUDA
command below builds the missing logit cache once using the local weights,
the full robustness run, its slice manifest and the conformal probability cache.
It does no training, temperature fitting or data preparation.

```bash
# Only when building a new OOD cache
python -m scripts.cache_ood

# Offline scoring from the saved arrays
python -m src.cli ood --model all
python -m src.cli ood --model distilbert --set ood.validation_fpr=0.05
python -m src.cli ood --smoke
python -m pytest tests/test_ood.py tests/test_ood_cache.py tests/test_ood_run.py
```

Use any fitted model ID, `neural` or `all`. Smoke mode reads the expanded smoke
run named in `runs/last_expanded_smoke_path.txt` and checks clean scoring only.
Unavailable comparisons are listed in the manifest. The CLI never starts
inference to fill a gap.

| Key in `configs/default.yaml` | Default | Meaning |
|---|---:|---|
| `robustness.ood.validation_fpr` | 0.05 | Target upper bound on the fraction of validation articles flagged. Use `--set ood.validation_fpr=...` to change it. |
| `robustness.ood.shuffle_seed` | 1729 | Seed for a shared permutation of words within each test article. Changing it requires a new cache with that seed. |

The replay verifies the perturbation hashes and ordered HuffPost IDs before
scoring. For `headline`, `truncate_16`, `typos_0.05` and `huffpost_full`, the
neural replay must reproduce every saved class probability within `1e-5`
absolute error using the original temperature. A mismatch stops the replay.
MSP uses the saved probabilities for these four views.

The extra `word_shuffle` control keeps each article's words and original label
while scrambling word order. This tests sensitivity to word order and retains
news vocabulary. It cannot establish performance on a genuinely unrelated
domain. The new control has no prior probability reference. The replay stores
only logits in its archives and records the seed, ordered text SHA-256 and ID
hashes in the cache manifest. It never writes shuffled text.

### Read the OOD results

For each score and training seed, sort the `n` validation scores in ascending
order. Use the value at one-based rank `n - floor(n * validation_fpr)` as the
cutoff. Flag only scores strictly above it. Ties can lower the observed rate.
The same cutoff applies to clean AG News test articles and all shifted views.

- `flagged_rate` gives the share of articles flagged. `error_recall` gives the
  share of all top-1 errors caught by the flag and is blank when there are no errors.
- AUROC compares clean test scores with each shifted view as the positive class.
  A value near 0.5 indicates little separation. `fpr95` is the lowest clean
  false-positive rate that detects at least 95% of the shifted view. This ROC
  diagnostic has no effect on the validation cutoff. Both fields are blank on
  the clean reference row.
- Each `ood-<timestamp>/` folder contains `ood.csv`, `ood.json`, an
  `ood_manifest.json` with checksums, and local MLflow tracking. Neural rows
  report the mean and sample standard deviation over seeds 42, 43 and 44.
  TF-IDF and `embed_lr` have one run each. JSON keeps each seed's actual cutoff.
- The gitignored `scores/<model>/seed-<seed>.npz` files contain per-article IDs,
  scores and flags. For example, `test__ids`, `test__msp` and `test__msp__flag`
  share row order. AG News IDs are zero-based positions within the split,
  and HuffPost IDs come from the mapped cohort.

### Observed separation

Both HuffPost and AG News contain news articles. Across the 14 model and
score combinations in the full run, HuffPost AUROC ranged from 0.6145 to
0.7921. Detecting 95% of the HuffPost articles would also flag 69.29% to
91.42% of clean AG News articles. The distributions overlap substantially.

At the validation cutoff targeting 5% false positives, DistilBERT energy
flagged 4.76% of clean articles and 27.80% of HuffPost articles, catching
50.55% of the HuffPost classification errors. Its word-shuffle AUROC was
0.5155, close to chance. These DistilBERT values average the three seeds.

## Multi-seed comparison

**Estimated time on the 6 GB RTX 4050 Laptop GPU is 2½–3 hours for the six neural
models across all three seeds** with BF16, 96 tokens, batch 128, three epochs and
cached weights. The original CNN, BERT, LoRA BERT and student logs total 377 seconds
per seed. Warmed-up synthetic training batches measured about 287 ms for DistilBERT
and 521 ms for DeBERTa, with validation batches around 80 and 144 ms. At 2,529
training and 282 validation batches per model per seed, the estimate is 124 minutes
for training and validation, with extra time for tokenization, teacher predictions,
checkpointing, scoring and thermal throttling. Downloads, OOM retries and LLM
generation can add time. See the [3-seed results](#3-seed-results) for the completed comparison.

Use a checkout with the original AG News snapshot already prepared under `data/`.
The suite reads the manifest and verifies the processed Parquet files without
running data preparation. It stops on missing, corrupt or mismatched data.

```bash
python -m src.cli multiseed --smoke
python -m src.cli multiseed --smoke --resume
python -m src.cli multiseed --model neural
python -m src.cli multiseed --model neural --resume
```

Smoke mode uses one epoch and takes the first 32 training, 8 validation and 8
test articles per class from the existing splits, retaining their original order.
It uses the same 128/32/32 articles for all seeds and the offline LLM mock.
Full mode uses the entire original training, validation and test partitions.
The input manifest, file hashes and fingerprints of the actual ordered rows
appear in the suite manifest. Each run also logs its training seed, split seed
and ordered row fingerprints in MLflow and `run.json`.

The full neural command covers CNN, BERT, LoRA BERT, the student, DistilBERT
and DeBERTa. Each student uses its own seed's teacher. With no model filter,
the suite also includes MiniLM logistic regression and both LLM variants.
The all-model run requires the configured LLM backend and can take longer.
Use a separate output directory for a different comparison.

```bash
python -m src.cli multiseed --set output=runs/all-seeds
python -m src.cli multiseed --model cnn --set output=runs/cnn-seeds
```

The suite uses `runs/multiseed` by default and `runs/multiseed-smoke` for smoke.
Each seed has its own `seed-42`, `seed-43` or `seed-44` directory with independent
checkpoints, model files and a local MLflow database unless a tracking server
is configured. The suite never reuses `runs/full` or `runs/smoke`. A nonempty
directory requires `--resume` with the same command, settings and data.
Resume verifies completed artifacts, skips completed models and restores an
interrupted neural model from its last completed epoch when available.

| Setting | Default | Purpose |
|---|---|---|
| `seed` | 42 | Fixed split seed for this suite. The data fingerprint includes it |
| `run_seed` | `null` | Preserves single-run behavior. The suite assigns it independently per run |
| `multiseed.seeds` | `[42, 43, 44]` | Distinct training seeds beginning with 42 |
| `multiseed.bootstrap_seed` | 1729 | Fixed RNG seed for shared test-row resampling |
| `eval.bootstrap` | 2,000 full or 100 smoke | Number of paired resamples |

The training seed controls initialization, training order and augmentation.
Few-shot prompts use that seed to order and choose training demonstrations.
Decoding stays fixed. TF-IDF, MiniLM logistic regression and the zero-shot LLM
run only once at seed 42. Their standard deviations are left blank.

Read `report.html` or `MODEL_CARD.md` for validation-ranked results and
`results.csv` and `per_seed.csv` for the numerical values. For repeated models
the report gives the mean and sample standard deviation of macro-F1 across
seeds. Each bootstrap draw uses the same test indices for every seed and the
TF-IDF baseline. It computes four-class macro-F1 on those rows, averages
model-minus-baseline differences over the fitted seeds, then takes the 2.5th
and 97.5th percentiles over draws. These pointwise intervals describe test-row
uncertainty conditional on the observed training runs. An interval spanning
zero leaves the direction of the difference uncertain. Select models using
validation scores only.

## Reading the Pareto chart

Open [the offline report](reports/full/report.html#pareto) locally or visit
[`/report`](http://127.0.0.1:8000/report#pareto) while serving the app.
Each point is labeled with its model ID and profile. Higher test macro-F1 is
better, faster CPU inference is to the left on a log scale, and bubble area
represents total parameters including frozen weights. A ring marks a model
when no other point improves a measure without worsening another. The table
under the chart gives exact counts and the same comparison in text.

The linked report covers the eight fitted models in the [expanded benchmark](#3-seed-results).
Its `not run` entries for Qwen apply only to that benchmark. The
[standalone LLM results](#standalone-llm-baselines) are separate from the chart.
The six neural models have vertical bars of ±1 sample standard deviation
across training seeds. TF-IDF and `embed_lr` are marked `single-run`.
Paired bootstrap intervals describe test-set sampling separately.

Both profiles use `eval.bench_runs=100` after three warm-ups. The timer
includes preprocessing and inference on the same first test article within
each run. The CSV records `profile`, `status`, `latency_method`, `bench_runs`
and `warmup_runs`. A different repetition count, missing timing evidence,
remote API, mock backend or missing parameter count excludes a point.
Earlier local LLM timings used a prebuilt prompt and are ineligible. Smoke
checks have separate reports and never supply points or error bars to the
full report. To resume a pre-change eight-repeat smoke suite, include
`--set eval.bench_runs=8` to match its saved configuration.

Run these from the project root with the environment active and the AG News
snapshot and model weights cached. The smoke checks use fresh output paths.

```bash
python -m pytest tests/test_pareto.py
python -m src.cli smoke --set output=runs/pareto-smoke --set data.root=runs/pareto-smoke/data
python -m src.cli multiseed --smoke --set output=runs/pareto-seeds
```

Open `report.html` in each output folder. The multi-seed smoke chart should
show six neural error bars, two single-run models and no mock LLM points.
The chart depends on the CPU, software and article length. AG News alone
cannot predict performance on other news sources. Choose models using
validation scores only.

## Full-run results

### 3-seed results

The six neural models report mean ± sample standard deviation across training
seeds **42, 43 and 44**. TF-IDF and `embed_lr` ran once at seed 42. All runs
used the same 7,600 AG News test articles.

| Model | Test macro-F1 | Δ vs TF-IDF | 95% CI for Δ | Parameters | CPU ms/article |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression | 0.9221 | Reference | — | 480,004 | 1.42 |
| Text CNN | 0.9102 ± 0.0028 | -0.0119 | [-0.0162, -0.0081] | 3,023,236 | 0.74 |
| Fine-tuned BERT | 0.9145 ± 0.0003 | -0.0076 | [-0.0121, -0.0035] | 4,386,436 | 2.11 |
| LoRA BERT | 0.9212 ± 0.0006 | -0.0009 | [-0.0060, +0.0039] | 28,898,824 | 19.46 |
| Distilled student | 0.8993 ± 0.0020 | -0.0228 | [-0.0273, -0.0184] | 1,468,452 | 0.37 |
| DistilBERT with LoRA | 0.9338 ± 0.0016 | +0.0117 | [+0.0070, +0.0166] | 67,845,128 | 53.23 |
| DeBERTa-v3-small with LoRA | 0.9295 ± 0.0005 | +0.0074 | [+0.0025, +0.0125] | 142,786,568 | 94.07 |
| MiniLM + logistic regression (`embed_lr`) | 0.8954 | -0.0267 | [-0.0330, -0.0208] | 22,566,916 | 15.78 |

Δ is test macro-F1 minus the TF-IDF score. Each of 2,000 paired bootstrap
draws (seed 1729) used the same test articles for each model and the baseline.
The 95% confidence intervals reflect test-set sampling. The ± values measure
variation across training seeds. DistilBERT and DeBERTa both had positive
intervals against TF-IDF. LoRA BERT’s interval includes zero.

The CPU benchmark on this laptop measured preprocessing and inference on the
first test article over 100 repetitions after three warm-ups. Each latency is
the median for one run or the mean of the three run medians. DistilBERT took
about **53 ms per article** and TF-IDF took **1.4 ms**. Timings depend on the
hardware and article length.

The [expanded scores](reports/full/results.csv) come from
`runs/expanded-20261219-204419/results.csv`. The
[robustness report](reports/full/report.html#robustness) uses `robustness.csv`
and `robustness.json` from the same run’s `robustness-20261220-010327/` folder.

<details>
<summary>Original five-model benchmark (seed 42)</summary>

The [original scores](reports/full-original-5models/results.csv) and [offline report](reports/full-original-5models/report.html)
include training times, calibration and error analyses for that run.

Seed 42, **107,828 training**, **11,981 validation** and **7,600 official test** articles. The data pipeline removed 11 overlapping training articles, 46 rows with conflicting labels and 134 other duplicates. It compares case-folded normalized text after Unicode, HTML and whitespace cleanup. Paraphrases can still cross partitions.

| Model | Validation macro-F1 | Test macro-F1 | Test accuracy | Parameters | Trainable | Training seconds | CPU median ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.92181 | **0.92210** | 92.22% | 480,004 | 480,004 | 22.03 | 1.446 |
| CNN from scratch | 0.91709 | 0.90932 | 90.95% | 3,023,236 | 3,023,236 | 19.18 | 0.729 |
| Fine-tuned BERT | 0.91487 | 0.91418 | 91.43% | 4,386,436 | 4,386,436 | 42.92 | 2.584 |
| LoRA BERT | 0.92066 | 0.92178 | 92.18% | 28,898,824 | 133,124 | 297.90 | 27.053 |
| Distilled student | 0.90439 | 0.90001 | 90.03% | 1,468,452 | 1,468,452 | 16.60 | 0.392 |

The neural runs used three epochs, BF16, one RTX 4050 Laptop GPU with 6 GB VRAM, batch size 128 and 96 WordPiece positions. Neural timings include validation and exclude tokenization, downloads and teacher-logit generation. Baseline timing includes vocabulary fitting. Linear parameter counts exclude the vocabulary and IDF table. CPU timings cover preprocessing and a single article after warm-up with 100 repetitions. Hardware, drivers and input length affect these numbers.

The baseline averaged 0.9206 macro-F1 across five stratified training folds. Its test advantage over LoRA was 0.00031 with a paired 95% bootstrap interval of −0.00522 to +0.00570. The two models were close on this split. LoRA had the lowest calibrated negative log likelihood at 0.22577. The baseline most often confused Business with Sci/Tech, with 257 errors between those two labels.

</details>

### Standalone LLM baselines

Qwen2.5-0.5B-Instruct ran locally once per prompt variant on the 11,981 AG News
validation articles and 7,600 test articles, without training or fine-tuning.
Greedy decoding allowed up to 8 new tokens per answer. Each article was limited
to 512 characters. The four-shot prompt used one training example per class.

| Variant | Test macro-F1 | Test accuracy | Unparseable test replies |
| --- | ---: | ---: | ---: |
| Zero-shot (`llm_zero`) | 0.3644 | 45.4% | 33 of 7,600 |
| Four-shot (`llm_few`) | 0.1275 | 26.4% | 11 of 7,600 |

The four-shot prompt produced fewer unparseable replies but lower accuracy.
It labeled **7,477 of 7,600 articles (98.4%)** as Business and never predicted
Sci/Tech. The zero-shot prompt produced World or Business for 94.6% of articles.
Its 33 unparseable replies came from 2 World and 31 Sci/Tech articles.
All unparseable replies counted as errors.

These results describe one small model, one prompt design and one selection
of examples. The run files remain local under `runs/llm/` and are excluded
from the published report and the robustness suite.

## Robustness

The eight fitted models scored the AG News test articles and 18,677 mapped
HuffPost articles without retraining. **All 20 model and seed combinations
reproduced their stored clean macro-F1 exactly.** The six neural models and
`embed_lr` ran on CUDA. TF-IDF ran on CPU.

Values are macro-F1. The three-seed means use seeds 42, 43 and 44. The two
single runs use seed 42. The [Qwen baselines](#standalone-llm-baselines) were
evaluated only on the original AG News validation and test sets.

| Model | Clean | First sentence | 16 tokens | 5% typos | HuffPost |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression · single run | 0.9221 | 0.9078 | 0.8867 | 0.9058 | 0.7132 |
| Text CNN · 3-seed mean | 0.9102 | 0.8940 | 0.8269 | 0.8723 | 0.6779 |
| Fine-tuned BERT · 3-seed mean | 0.9145 | 0.8973 | 0.8392 | 0.8954 | 0.7443 |
| LoRA BERT · 3-seed mean | 0.9212 | 0.8982 | 0.8181 | 0.9005 | 0.7506 |
| Distilled student · 3-seed mean | 0.8993 | 0.8848 | 0.8305 | 0.8687 | 0.6701 |
| DistilBERT with LoRA · 3-seed mean | 0.9338 | 0.9165 | 0.8587 | 0.9190 | 0.7967 |
| DeBERTa-v3-small with LoRA · 3-seed mean | 0.9295 | 0.9080 | 0.8490 | 0.9124 | 0.7546 |
| MiniLM + logistic regression (`embed_lr`) · single run | 0.8954 | 0.8830 | 0.8336 | 0.8807 | 0.7874 |

**Reading the scores**

- DistilBERT scored 0.9338 on clean AG News, 0.9165 on first sentences,
  0.9190 with 5% typos and 0.7967 on HuffPost. Its HuffPost score was
  0.0093 above `embed_lr`, more than the spread across its three seeds
  (0.7949–0.7990).
- Starting from a lower clean score of 0.8954, `embed_lr` scored 0.7874 on
  HuffPost in a single run. It had the smallest clean-to-HuffPost drop,
  0.1080 (95% CI 0.0988–0.1168). DistilBERT’s drop was 0.1371
  (0.1298–0.1448). The drop intervals for BERT, LoRA BERT and DeBERTa overlap.
- At 16 tokens, TF-IDF scored 0.8867. Its drop of 0.0353 (95% CI
  0.0292–0.0414) was smaller than the drops for the other seven models.

### Interpretation and limits

- The slice intervals measure **drops** (clean minus slice) under article
  resampling. They do not measure training-seed variation or establish a
  pairwise ranking of the models’ raw scores.
- The first sentence approximates a headline because AG News merges title
  and description. A 16-token budget retains different amounts of text.
  TF-IDF counts words, the BERT family counts WordPieces including special
  tokens, and DeBERTa uses SentencePiece. Comparisons across tokenizer
  families are therefore limited.
- HuffPost is the only external source. The mapping keeps five editorial
  categories (World News, Sports, Business, Science and Tech), combining
  Science and Tech as Sci/Tech. Absolute scores partly reflect this mapping.
  The leakage audit found no exact or near duplicates against AG News
  training or validation, so the mapped and de-duplicated sets were identical.
- The time comparison covers HuffPost only. The later balanced sample has
  just 564 articles versus 6,448 earlier, so the comparison is inconclusive.

The expanded run’s local `report.html#robustness` includes the other slices,
per-class scores and 95% bootstrap intervals for drops.

## Training and reproducibility

- [Default config](configs/default.yaml) and [smoke overrides](configs/smoke.yaml) use OmegaConf. Repeat `--set` for typed overrides. Use a fresh run path when experimenting, for example `python -m src.cli pipeline --set output=runs/experiment2 --set train.batch_size=64 --set train.accumulation=2`. Changing the seed or split also requires a separate data root to preserve an existing dataset.
- The Hugging Face loader reads pinned Parquet files. We verify SHA-256 for raw data, processed files, tokenizer, configuration and pretrained weights. DVC tracks raw and processed data. Add your own authorized remote to share a cache. The code never pushes to a remote.
- Model identifiers are `baseline`, `cnn`, `bert`, `lora`, `student`, `distilbert`, `deberta`, `embed_lr` and `llm`. The CNN uses widths 3, 5 and 7. BERT uses [two 128-wide layers](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2). PEFT applies rank-16 LoRA to query and value projections in [four 512-wide layers](https://huggingface.co/google/bert_uncased_L-4_H-512_A-8). The student blends hard-label loss using TRL with temperature-scaled KL on the teacher’s original training rows. Training the student automatically builds a missing teacher.
- Training uses SDPA for BERT, non-reentrant gradient checkpointing, gradient clipping, warmup followed by cosine decay, early stopping and EMA validation. Conservative word deletion applies to neural training examples except the aligned student data. Configurable accumulation defaults to two steps in smoke mode and one on the full run.
- Accelerate selects BF16 or FP16 on CUDA and FP32 on CPU. It enables TorchDynamo’s Inductor backend for `torch.compile` automatically on Linux CUDA. Set `--set train.compile=false` to disable it. Windows ran in eager mode. Multiple visible GPUs trigger single-node DDP through torchrun. Configure `CUDA_VISIBLE_DEVICES` before launch to limit the devices.
- A CUDA memory failure halves the microbatch and increases accumulation. DDP retries all ranks together. At batch size one the error propagates. Resume uses the last complete epoch and requires the same training config, model, data and world size. Only restore trusted local Accelerate checkpoints or joblib artifacts.
- Optuna uses a seeded TPE sampler with median pruning and validation-only selection. The study persists in `runs/full/tuning/optuna.db`. Apply the selected overrides from `tuning/best.json` to a separate CNN run. The default pipeline keeps the recorded hyperparameters fixed.
- MLflow logs training settings, history, versions and metrics into each run’s SQLite database. Set `MLFLOW_TRACKING_URI` before training to use an authorized MLflow server. Model files remain local. GitHub Actions runs quality checks, CPU smoke, resume and container health checks. Run `python -m pre_commit install` in a Git checkout with the environment active to enable hooks.

## Serving and monitoring

Validation macro-F1 selects the default between the exported linear classifier and the original student. Test scores report performance after selection. The linear ONNX graph gathers sparse coefficients. Its standalone encoder reproduces the original TF-IDF transform. Export checks all validation and test logits against scikit-learn at a tolerance of 1e-9.

| Bundle under runs/full | Test macro-F1 | Local median ms | Purpose |
|---|---:|---:|---|
| bundle and bundle-linear | 0.92210 | 0.125 | Default classifier |
| bundle-fp32 | 0.89975 | 0.107 | Full-precision ONNX student |
| bundle-int8 | 0.89948 | 0.106 | Smallest student graph |

The ONNX student graphs occupy 5.88 MB and 1.47 MB. Their scores fall slightly below the 0.90 target. The PyTorch student score used the training precision. Small numerical differences can change close decisions. Export recalibrates each graph using validation logits. [Benchmark details](reports/full/benchmark.json) include latency percentiles and artifact hashes are in each manifest. These timings exclude network and HTTP overhead. The full pipeline generates the alternative bundles.

The service verifies checksums and warms the model before accepting requests. It accepts up to 32 articles per batch, 4,096 characters per article and 2 MiB per request. Responses include the predicted label, calibrated probabilities and model version. Logs contain service metadata and timing. Temperature scaling does not guarantee reliable confidence on new sources.

Run `docker compose up --build --wait` from this directory with a complete bundle. The container runs as an unprivileged user with a read-only model mount and binds to loopback. Set `BUNDLE_DIR` to `runs/full/bundle-int8` or a retained `runs/full/versions` subdirectory and restart to switch versions. Use `docker compose down` to stop. Add authentication, TLS and rate limits at your ingress before exposing the API externally.

The [drift report](reports/full/drift.json) compares up to 10,000 training examples with incoming articles using five numeric descriptors and Bonferroni-adjusted KS thresholds. It found zero drifted descriptors in the official test comparison. This check cannot detect every semantic shift. Review recent labeled examples, per-class metrics and calibration before deploying to a new domain. These labels describe topics and do not verify claims.

### API reliability

`POST /predict` and each item in `POST /batch`'s `predictions` array include
an optional `reliability` object. The top label, confidence, probabilities,
version, request limits and status codes are unchanged.

For example, the default TF-IDF bundle returned this response to
`{"text":"The team won the championship after a thrilling final."}`.

```json
{
  "label": "Sports",
  "confidence": 0.997086403149277,
  "probabilities": {
    "World": 0.0023598678759450815,
    "Sports": 0.997086403149277,
    "Business": 0.0003442827233263498,
    "Sci/Tech": 0.0002094462514516681
  },
  "version": "f22b44f27e2f365049b4",
  "reliability": {
    "prediction_set": ["Sports"],
    "set_size": 1,
    "needs_review": false,
    "ood_score": 0.997086403149277,
    "ood_flag": false
  }
}
```

| Field | How to read it |
|---|---|
| `prediction_set` | Labels in manifest order with LAC score `1 - p` at or below the validation quantile (α = 0.1). The set can be empty. |
| `set_size` | Number of labels in the set. |
| `needs_review` | True for an empty set or more than one label. |
| `ood_score` | Maximum calibrated probability (MSP), equal to `confidence`. Lower values are more unusual. The offline OOD report uses the complementary score `1 - MSP`. |
| `ood_flag` | True only when MSP is strictly below the validation cutoff. Ties stay unflagged. |

**Limitations.** Coverage is measured, with no guarantee for new articles.
Validation also informed temperature scaling and model selection. The TF-IDF
set contained the true label for 89.57% of AG News test articles (about 90%)
and only 59.87% of mapped HuffPost articles (about 60%). MSP did not
separate the shifted news source well (AUROC 0.7884, about 0.79). The flag
can miss shifted articles. Use `needs_review` for triage only. It provides
no safety guarantee and does not verify factual accuracy.

To regenerate the sidecar offline from the saved baseline artifacts, run
these commands from the repository root before starting or restarting the API.

```sh
python -m src.cli reliability-sidecar
python -m src.cli verify
```

The generator reads only the validation arrays in
`runs/full/models/baseline/predictions.npz`, verifies their labels against
`data/processed/val.parquet` and reconstructs probabilities with the saved
validation temperature. No model inference, training or refitting is needed.
With 11,981 validation rows the LAC quantile at rank
`ceil((n + 1) * 0.9)` is 0.423106. The lower MSP cutoff is 0.592661,
targeting a 5% validation false-positive rate. The API uses full precision.

`runs/full/bundle/reliability.json` records both methods, cutoffs, the
validation file SHA-256 and the probability array SHA-256 (row-major,
little-endian float64). It also binds them to the canonical bundle manifest.
At startup the service checks `reliability.json.sha256` and that binding
without writing to the read-only mount. A missing or invalid sidecar or
checksum produces a startup warning and `"reliability": null` for each
article. Nonlinear bundles also return null. The original graph and tokenizer
checks remain mandatory. Deploy the two sidecar files with their matching
bundle. Regeneration requires the local validation and model artifacts.

### Semantic drift monitoring

`monitor --semantic` runs the existing Evidently check and two tests on the
same articles using the frozen, pinned `all-MiniLM-L6-v2` encoder from
`embed_lr`. It requires the verified full AG News snapshot and local MiniLM
weights. The shift experiment also requires the cached mapped HuffPost
source. Missing inputs stop the command. It never downloads data, rebuilds
splits or updates the news classifiers.

```powershell
python -m src.cli monitor --semantic --smoke
python -m src.cli monitor --semantic
python -m src.cli monitor --semantic --set semantic.n_permutations=999 --set semantic.draws=20
python -m src.cli monitor --semantic --set monitor.current_csv=incoming.csv
python -m pytest tests/test_drift_semantic.py tests/test_drift_run.py
```

With a local CSV, the command compares samples from its `text` column to the
fixed training reference and skips the shift experiment. Supply at least
`sample_size` rows, with no blank articles. Plain `monitor` retains the
original descriptor-only workflow.

#### Settings

The keys live under `robustness.semantic` in `configs/default.yaml` so training
resume hashes stay unchanged. The CLI also accepts `--set semantic.<key>=...`.

| Key | Default | Purpose |
|---|---:|---|
| `sample_size` | 2000 | Articles per side. Multiples of 20 give exact mixture sizes. |
| `draws` | 10 | Current samples per shift or incoming CSV. |
| `null_draws` | 50 | Clean AG News test samples for estimating false alarms. |
| `n_permutations` | 500 | Label permutations for MMD and for each held-out classifier fold. |
| `seed` | 42 | Fixed training reference, current draws, folds and permutations. |
| `alpha` | 0.05 | Per-test alert threshold for MMD and the classifier. |
| `device` | auto | MiniLM uses CUDA when available. Choose `cpu` or `cuda` explicitly if needed. Statistics run on CPU. |

Smoke mode samples the same full sources using 20 articles per side, three
clean draws, two draws per shift, 49 permutations and CPU embeddings.
Its results check the workflow only.

#### How to read the tests

- **Evidently** runs two-sided KS tests on character and word counts, unique
  word fraction, digit fraction and uppercase fraction. A descriptor alerts
  at p ≤ 0.01. The dataset alert requires three of five. The report also
  counts draws with at least one descriptor alert.
- **MMD** measures the squared distance between the two sample distributions
  with an RBF kernel. The bandwidth is the median Euclidean distance over
  pooled, distinct row pairs. The biased estimate includes diagonal terms.
  The p-value is one plus the number of balanced permutations at least as
  extreme as observed, divided by one plus the number of permutations.
- **Classifier** fits logistic regression to distinguish reference from
  current embeddings. AUROC averages two stratified held-out folds. Within
  each fold the test permutes held-out labels against fixed scores. Twice
  the smaller one-sided p-value, capped at one, controls for the two folds.
  Both embedding tests alert at p ≤ `alpha`.

Each draw samples without replacement. The style shifts use the same test
rows as the paired clean draw. The first sentence approximates a headline.
The 5% typos reuse `robustness.slices.seed` and the word shuffle reuses
`robustness.ood.shuffle_seed`. Increasing HuffPost fractions replace nested
subsets of the same draw. The sports scenario samples 70% Sports and 30%
other topics from the test set. The tests see no topic labels.

Each run writes a new `runs/semantic-<profile>-<timestamp>/` folder.
`drift.html` and `drift.csv` summarize alerts and between-draw spread.
`drift.json` includes the test statistics, p-values, seeds and SHA-256 hashes
of the ordered embeddings. MLflow logs the summary locally. Article text
and embedding vectors stay in memory.

#### Observed detection rates

The full run used one fixed 2,000-article training reference, 2,000 current
articles per draw and 500 permutations. Counts show alerts per draw. The
last two columns give the mean ± sample standard deviation across draws.
MMD² is multiplied by 1,000 here for readability.

| Current sample | Evidently dataset | Any KS | MMD | Classifier | MMD² × 1,000 | CV AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Clean AG News | 0/50 | 2/50 | 1/50 | 0/50 | 0.400 ± 0.030 | 0.498 ± 0.011 |
| Mapped HuffPost | 10/10 | 10/10 | 10/10 | 10/10 | 8.821 ± 0.318 | 0.891 ± 0.005 |
| 70% Sports | 0/10 | 10/10 | 10/10 | 10/10 | 11.177 ± 0.188 | 0.730 ± 0.005 |
| First sentence | 10/10 | 10/10 | 8/10 | 5/10 | 0.485 ± 0.032 | 0.524 ± 0.008 |
| 5% typos | 0/10 | 10/10 | 10/10 | 10/10 | 9.876 ± 0.078 | 0.970 ± 0.001 |
| Word shuffle | 0/10 | 0/10 | 10/10 | 10/10 | 5.591 ± 0.092 | 0.935 ± 0.002 |
| 5% HuffPost | 0/10 | 0/10 | 2/10 | 0/10 | 0.418 ± 0.039 | 0.500 ± 0.012 |
| 10% HuffPost | 3/10 | 10/10 | 7/10 | 1/10 | 0.482 ± 0.042 | 0.511 ± 0.011 |
| 25% HuffPost | 10/10 | 10/10 | 10/10 | 10/10 | 0.915 ± 0.069 | 0.563 ± 0.009 |
| 50% HuffPost | 10/10 | 10/10 | 10/10 | 10/10 | 2.492 ± 0.152 | 0.671 ± 0.009 |

Shuffling words preserves all five descriptors. Both embedding tests
detected it in every draw. With 70% Sports, character count and digit
fraction triggered individual alerts every time, below Evidently's
three-column dataset threshold. For first sentences, Evidently alerted
every time while MMD missed two draws and the classifier missed five.
At 5% HuffPost, all three methods missed most draws. The first tested
mixture with unanimous detection was 25%.

The clean false-alarm rates were 0% for Evidently's dataset alert, 2% for
MMD and 0% for the classifier. These are estimates for one reference and
overlapping samples. Ten draws per shift give coarse detection rates.
A drift alert can reflect style, source or topic mix, and says nothing
directly about a change in classification accuracy.

## Training label audit

The audit ranks training articles for human review. It reads verified local
AG News splits and the pinned MiniLM assets. It leaves every stored label,
split and fitted classifier unchanged. No downloads or Cleanlab install are
required.

```powershell
python -m src.cli audit --smoke
python -m src.cli audit
python -m src.cli audit --set audit.self_confidence=0.20 --set audit.agreement=0.70
python -m pytest tests/test_audit.py tests/test_audit_run.py
```

The two views share five shuffled, stratified folds on **training articles
only**. Every article gets one held-out probability vector from each view.
Each TF-IDF fit learns its own vocabulary and IDF weights from the other
four folds. The frozen MiniLM encoder from `embed_lr` runs once in memory.
Each fold fits a fresh logistic regression head on the other four folds.
Both views use their raw `predict_proba` outputs. Validation temperatures,
validation scores and test scores play no role in flagging rows.

Settings live under `robustness.audit` in `configs/default.yaml`. The CLI
accepts `--set audit.<key>=<value>`.

| Key | Default | Meaning |
|---|---:|---|
| `seed` | 42 | Stratified fold assignment and both fold classifiers. The original split stays fixed. |
| `self_confidence` | 0.20 | Both views must give the recorded class a probability strictly below this bound. |
| `agreement` | 0.70 | Each view must give the same unique alternative top class at least this probability. |
| `device` | auto | MiniLM uses CUDA when available. Choose `cpu` or `cuda` explicitly. All classifier fits use CPU. |

Self-confidence is the out-of-fold probability of the recorded label. Review
priority is one minus the mean of the two self-confidences. Ties are ordered
by the zero-based position in the processed training split (`train_id`).
A high score can reflect a mislabeled article, an ambiguous topic or a
mistake shared by both classifiers.

### Estimating class noise

The NumPy confident-joint calculation uses all training rows independently
of the review cutoffs. Average the two probability vectors. For each class,
set its threshold to the mean probability assigned to that class among rows
carrying that label. Count each row against the highest-probability class
that reaches its threshold. Leave ties and rows with no qualifying class
unassigned. Scale each row of the count matrix back to its recorded class
size, rounding by largest remainder. The estimated noise rate for a given
class is its off-diagonal share. Classes with no evidence have no estimate.
These are model-based estimates. Human review is needed to confirm errors.

### Outputs and removal diagnostic

Each invocation creates a new Git-ignored `runs/audit-<profile>-<timestamp>/`
folder. Smoke mode uses the prepared smoke splits and can flag zero rows.

- `audit.csv` contains the ranked flags, IDs, folds, given and suggested
  labels, probabilities and agreeing model names. It contains no article text.
- `audit_review.csv` adds text and a blank `human_label` column for up to
  the 40 highest-ranked flags. Keep this file local. It is excluded from
  MLflow. Its checksum describes the blank review sheet before annotation.
- `audit_manifest.json` records data and fold hashes, seeds, model settings,
  directional pair counts, raw and rescaled confident joints, noise estimates
  and the diagnostic scores. Local MLflow tracks the text-free outputs.

After the audit fixes the flags, a CPU diagnostic fits the same TF-IDF
baseline twice, once on all training rows and once with the flagged rows
excluded in memory. Both fits use identical hyperparameters and the unchanged
validation and test sets. The diagnostic discards both fits. It does not
select a model, change any labels or replace the production baseline.

### Full audit results

The default five-fold audit flagged **2,094 of 107,828 training articles
(1.94%)**. Rows below show the recorded label and columns show the suggested
label. The final column uses the separate confident-joint estimate.

| Recorded label | → World | → Sports | → Business | → Sci/Tech | Flagged | Estimated noise |
|---|---:|---:|---:|---:|---:|---:|
| World | — | 393 | 344 | 198 | 935 | 3.85% |
| Sports | 23 | — | 6 | 7 | 36 | 0.12% |
| Business | 142 | 33 | — | **588** | 763 | 3.97% |
| Sci/Tech | 129 | 19 | **212** | — | 360 | 2.16% |

Business and Sci/Tech accounted for 800 flags in both directions combined
(38.2% of flags). The confident joint estimated 2.53% overall noise after
rescaling the confident counts. It left 28,988 rows unassigned before
rescaling. Both views can share mistakes, especially for articles that
cover several topics.

| CPU diagnostic | Training rows | Validation macro-F1 | Test macro-F1 | Business ↔ Sci/Tech test errors |
|---|---:|---:|---:|---:|
| All training articles | 107,828 | 0.921806 | 0.922096 | 257 |
| Excluding flags in memory | 105,734 | 0.921878 | 0.924018 | 243 |

The validation difference was +0.000072 and the test difference was
+0.001922. This single diagnostic does not establish that removing the
flagged articles would improve future predictions.

## Verification scope

The local checks covered Windows CPU and single-GPU smoke runs, a complete GPU training run, real checkpoint recovery, both notebooks, ONNX parity and loopback HTTP. The OOM and DDP retry paths used simulated failures. The Docker build, GitHub-hosted CI, Linux compilation and physical multi-GPU run require their corresponding environments.
