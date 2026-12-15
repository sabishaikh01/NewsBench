# NewsBench

A reproducible ML project for routing English news articles to **World, Sports, Business or Sci/Tech**. It compares five approaches on [AG News](https://huggingface.co/datasets/fancyzhx/ag_news), then serves a calibrated ONNX classifier through FastAPI.

![NewsBench showing the topic prediction and confidence for a sample technology headline](docs/classifier.png)

**Measured result** — TF-IDF with logistic regression reached **0.92210 test macro-F1** against a target above 0.90. [Read the model card](reports/full/MODEL_CARD.md), [compare the scores](reports/full/results.csv) or [download the interactive report](reports/full/report.html). Open the HTML file locally to inspect each model's error patterns and calibration.

## Start here

Run commands from the folder containing this README. Use Python 3.11–3.13 and uv. The first training run needs internet access for the dataset and BERT weights. There are no API keys to configure.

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
| Check all five models in one epoch | `python -m src.cli smoke` |
| Prepare the full dataset and check hashes | `python -m src.cli prepare` |
| Reproduce the DVC data stage | `python -m dvc repro prepare` |
| Train all models, evaluate, export, check the API and measure drift | `python -m src.cli pipeline` |
| Train one model | `python -m src.cli train --model lora` |
| Resume training from the latest complete epoch | `python -m src.cli train --model lora --resume` |
| Run the Optuna CNN search | `python -m src.cli tune --set tune.trials=15` |
| Score stored predictions, including cross-validation | `python -m src.cli evaluate` |
| Visualize fine-tuned BERT attention | `python -m src.cli explain` |
| Export and benchmark trained models | `python -m src.cli export` |
| Check drift against the official test set | `python -m src.cli monitor` |
| Check drift against a local CSV containing a text column | `python -m src.cli monitor --set monitor.current_csv=incoming.csv` |
| Execute both notebooks into the run folder | `python scripts/notebooks.py full` |
| Regenerate the interactive report | `python scripts/report.py full` |
| Test the current serving bundle in-process | `python -m src.cli verify` |
| Serve the default bundle | `python -m src.cli serve --port 8000` |

With GNU Make, use `make smoke`, `make train MODEL=lora`, `make pipeline DEVICE=cu128`, `make eval`, `make report`, `make check` or `make serve PROFILE=smoke`. Make uses the CPU extra unless you specify `DEVICE=cu128`. Bash wrappers include `bash scripts/train.sh --smoke`, `bash scripts/eval.sh --smoke` and `bash scripts/serve.sh --smoke`.

**Smoke mode** trains on 128 articles, validates on 32 and scores 32. It runs two short Optuna trials, two-fold baseline cross-validation, export, HTTP contract checks, drift analysis and report generation in `runs/smoke`. The smoke profile uses a smaller LoRA backbone. Its scores only check the pipeline. Use `--smoke` with individual commands or `smoke` as the notebook and report argument.

**Fresh checkout or ZIP** — DVC requires a Git repository. Run `git init` inside an unpacked ZIP before the DVC command if it has no repository. The ordinary preparation and pipeline commands work without Git. Training generates checkpoints, raw data, prediction arrays and MLflow logs locally. Published metrics are under `reports/full`. New runs write to `runs/full` by default. Use `--set output=runs/experiment2` to keep the checked-in serving bundle unchanged.

## Architecture

```mermaid
flowchart TD
    A[AG News pinned Parquet] --> B[Validate schema and hashes]
    B --> C[Normalize, remove overlaps, stratify]
    C --> D[DVC data snapshot]
    D --> E[TF-IDF and logistic regression]
    D --> F[Text CNN]
    D --> G[Fine-tuned BERT]
    D --> H[LoRA BERT]
    H -->|training logits| I[Distilled student]
    D --> I
    E & F & G & H & I --> J[Validation calibration and held-out metrics]
    J --> K[Model card and interactive comparison]
    E & I --> L[ONNX export and parity checks]
    L --> M[Versioned CPU bundles]
    M --> N[FastAPI single and batch inference]
    D --> O[Evidently drift reports]
```

## Full-run results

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

## Training and reproducibility

- [Default config](configs/default.yaml) and [smoke overrides](configs/smoke.yaml) use OmegaConf. Repeat `--set` for typed overrides. Use a fresh run path when experimenting, for example `python -m src.cli pipeline --set output=runs/experiment2 --set train.batch_size=64 --set train.accumulation=2`. Changing the seed or split also requires a separate data root to preserve an existing dataset.
- The Hugging Face loader reads pinned Parquet files. We verify SHA-256 for raw data, processed files, tokenizer, configuration and pretrained weights. DVC tracks raw and processed data. Add your own authorized remote to share a cache. The code never pushes to a remote.
- Model identifiers are `baseline`, `cnn`, `bert`, `lora` and `student`. The CNN uses widths 3, 5 and 7. BERT uses [two 128-wide layers](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2). PEFT applies rank-16 LoRA to query and value projections in [four 512-wide layers](https://huggingface.co/google/bert_uncased_L-4_H-512_A-8). The student blends hard-label loss using TRL with temperature-scaled KL on the teacher’s original training rows. Training the student automatically builds a missing teacher.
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

## Verification scope

The local checks covered Windows CPU and single-GPU smoke runs, a complete GPU training run, real checkpoint recovery, both notebooks, ONNX parity and loopback HTTP. The OOM and DDP retry paths used simulated failures. The Docker build, GitHub-hosted CI, Linux compilation and physical multi-GPU run require their corresponding environments.
